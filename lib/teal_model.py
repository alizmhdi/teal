import pickle
import time
import json
import sys
import os
from tqdm import tqdm
from networkx.readwrite import json_graph

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import DataLoader

from .teal_actor import TealActor
from .teal_env import TealEnv
from .utils import print_


class Teal():
    def __init__(self, teal_env, teal_actor, lr, early_stop, rank=0, world_size=1):
        """Initialize Teal model.

        Args:
            teal_env: teal environment
            num_layer: number of flowGNN layers
            lr: learning rate
            early_stop: whether to early stop
            rank: process rank for distributed training
            world_size: total number of processes
        """

        self.env = teal_env
        self.actor = teal_actor
        self.rank = rank
        self.world_size = world_size
        self.is_distributed = world_size > 1

        # init optimizer
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)

        # early stop when val result no longer changes
        self.early_stop = early_stop
        if self.early_stop:
            self.val_reward = []

    @property
    def actor_module(self):
        """Return the underlying actor module (handles DDP wrapping)."""
        if self.is_distributed:
            return self.actor.module
        return self.actor

    def train(self, num_epoch, batch_size, num_sample):
        """Train Teal model.

        Args:
            num_epoch: number of training epoch
            batch_size: batch size
            num_sample: number of samples in COMA reward
        """

        for epoch in range(num_epoch):

            self.env.reset('train')

            # Get all training indices
            all_ids = list(range(self.env.idx_start, self.env.idx_stop))

            # Partition data across GPUs for distributed training
            if self.is_distributed:
                # Each rank gets a subset of the data
                ids_per_rank = len(all_ids) // self.world_size
                start_idx = self.rank * ids_per_rank
                end_idx = start_idx + ids_per_rank if self.rank < self.world_size - 1 else len(all_ids)
                ids = all_ids[start_idx:end_idx]
            else:
                ids = all_ids

            # Only show progress bar on rank 0
            batches = [ids[i:i+batch_size] for i in range(0, len(ids), batch_size)]
            if self.rank == 0:
                loop_obj = tqdm(
                    batches,
                    desc=f"Training epoch {epoch}/{num_epoch}: ")
            else:
                loop_obj = batches

            for idx in loop_obj:
                loss = 0
                for sample_idx in idx:
                    torch.cuda.empty_cache()

                    # Set environment index for this sample
                    self.env.idx = sample_idx
                    self.env.obs = self.env._read_obs()

                    # get observation
                    obs = self.env.get_obs()
                    # get action (use actor_module to handle DDP wrapping)
                    raw_action, log_probability = self.actor_module.evaluate(obs)
                    # get reward
                    reward, info = self.env.step(
                        raw_action, num_sample=num_sample)
                    loss += -(log_probability*reward).mean()

                self.actor_optimizer.zero_grad()
                loss.backward()

                # DDP automatically synchronizes gradients during backward
                self.actor_optimizer.step()

            # Synchronize after each epoch in distributed mode
            if self.is_distributed:
                dist.barrier()

            # early stop (only check on rank 0)
            if self.early_stop and self.rank == 0:
                self.val()
                if len(self.val_reward) > 20 and abs(
                        sum(self.val_reward[-20:-10])/10
                        - sum(self.val_reward[-10:])/10) < 0.0001:
                    break

        # Save model only on rank 0
        if self.rank == 0:
            self.actor_module.save_model()

    def val(self):
        """Validating Teal model."""

        self.actor.eval()
        self.env.reset('val')

        rewards = 0
        for idx in range(self.env.idx_start, self.env.idx_stop):

            # get observation
            problem_dict = self.env.render()
            obs = self.env.get_obs()
            # get action
            raw_action = self.actor_module.act(obs)
            # get reward
            reward, info = self.env.step(raw_action)
            # show satisfied demand instead of total flow
            rewards += reward.item()/problem_dict['total_demand']\
                if self.env.obj == 'total_flow' else reward.item()
        self.val_reward.append(
            rewards/(self.env.idx_stop - self.env.idx_start))

    def test(self, num_admm_step, output_header, output_csv, output_dir):
        """Test Teal model.

        Args:
            num_admm_step: number of ADMM steps
            output_header: header of the output csv
            output_csv: name of the output csv
            output_dir: directory to save output solution
        """

        self.actor.eval()
        self.env.reset('test')

        with open(output_csv, "a") as results:
            print_(",".join(output_header), file=results)

            runtime_list, obj_list = [], []
            loop_obj = tqdm(
                range(self.env.idx_start, self.env.idx_stop),
                desc="Testing: ")

            for idx in loop_obj:

                # get observation
                problem_dict = self.env.render()
                obs = self.env.get_obs()
                # get action
                start_time = time.time()
                raw_action = self.actor_module.act(obs)
                runtime = time.time() - start_time
                # get reward
                reward, info = self.env.step(
                    raw_action, num_admm_step=num_admm_step)
                # add runtime in transforming, ADMM, rounding
                runtime += info['runtime']
                runtime_list.append(runtime)
                # show satisfied demand instead of total flow
                obj_list.append(
                    reward.item()/problem_dict['total_demand']
                    if self.env.obj == 'total_flow' else reward.item())

                # display avg runtime, obj
                loop_obj.set_postfix({
                    'runtime': '%.4f' % (sum(runtime_list)/len(runtime_list)),
                    'obj': '%.4f' % (sum(obj_list)/len(obj_list)),
                    })

                # save solution matrix
                sol_mat = info['sol_mat']
                torch.save(sol_mat, os.path.join(
                    output_dir,
                    "{}-{}-{}-teal_objective-{}_{}-paths_"
                    "edge-disjoint-{}_dist-metric-{}_sol-mat.pt".format(
                        problem_dict['problem_name'],
                        problem_dict['traffic_model'],
                        problem_dict['traffic_seed'],
                        problem_dict['obj'],
                        problem_dict['num_path'],
                        problem_dict['edge_disjoint'],
                        problem_dict['dist_metric'])))

                PLACEHOLDER = ",".join("{}" for _ in output_header)
                result_line = PLACEHOLDER.format(
                    problem_dict['problem_name'],
                    problem_dict['num_node'],
                    problem_dict['num_edge'],
                    problem_dict['traffic_seed'],
                    problem_dict['scale_factor'],
                    problem_dict['traffic_model'],
                    problem_dict['total_demand'],
                    "Teal",
                    problem_dict['num_path'],
                    problem_dict['edge_disjoint'],
                    problem_dict['dist_metric'],
                    problem_dict['obj'],
                    reward,
                    runtime)
                print_(result_line, file=results)
                # break
