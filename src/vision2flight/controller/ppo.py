"""Batched residual PPO. One decision spans five 50 Hz flight commands."""
import torch
from torch import nn


def network(outputs):
    return nn.Sequential(nn.Linear(21, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, outputs))


class PPO:
    def __init__(self, device, count, epochs=4):
        self.epochs = epochs
        self.device, self.count = device, count
        self.actor = network(4).to(device)
        self.critic = network(1).to(device)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=.0005)

    def weights(self):
        return [p.detach().cpu().numpy().copy() for p in self.actor.parameters()]

    @torch.no_grad()
    def sample(self, tracks, sigma):
        # Short randomized segments. Integrate a reduced model of the inner
        # position loop with varying response times, drift and velocity kicks.
        n = self.count
        device = self.device
        def noise(cols=3):
            return torch.rand(n, cols, device=device)*2-1

        data, starts = tracks
        def random_start():
            return starts[torch.randint(len(starts), (n,), device=device)]

        index = random_start()
        shift = torch.zeros(n, 3, device=device)
        p = data[index, :3] + .10*noise()
        hold = p.clone()
        cmd = data[index, 3:].clone()
        v = cmd + .25*noise()
        wind = .24*noise()
        gain = 1+.15*noise(1)
        acceleration = torch.zeros_like(v)
        response = torch.tensor([.42, .42, 1.], device=device)
        # Randomize the time, clearance and duration of blocked/expired previews.
        onset = torch.randint(4, 30, (n,), device=device)
        end = onset + torch.randint(4, 18, (n,), device=device)
        kind = torch.randint(0, 10, (n,), device=device)
        gap = .68 + .34*noise(1)[:, 0]
        std = torch.tensor([sigma, sigma, sigma, .32], device=device)
        batch = []
        for t in range(48):
            if t in (14, 33):
                # Replace future points without resetting velocity or attitude.
                new = random_start()
                change = noise(1)[:, 0] > .60
                shift += (data[index, :3]-data[new, :3])*change[:, None]
                index = torch.where(change, new, index)
            target = data[index, :3] + shift
            vel = data[index, 3:]
            if t in (10, 30):
                v += .55*noise()
            active = (onset <= t) & (t < end)
            blocked = active & (kind < 2)
            stale = active & (kind == 2)
            stop = blocked | stale
            sensors = torch.stack((blocked, blocked*(1-gap), stale), 1)
            obs = torch.cat((5*(target-p), vel-v, vel, data[index+15, 3:]-vel,
                             cmd-vel, 5*(target-hold), sensors), 1)
            mean = self.actor(obs)
            eps = torch.randn_like(mean)
            action = mean + std*eps
            pause = action[:, 3] > 0
            correction = .55*action[:, :3].tanh()
            request = (data[index+6, 3:] + 1.8*(target-hold) + correction).clamp(-1, 1)
            prev, old_acc = cmd, acceleration
            before = p
            for _ in range(2):
                cmd = torch.where(pause[:, None], 0., cmd+.391*(request-cmd))
                hold = p + (hold+.05*cmd-p).clamp(-.25, .25)
                desired = (12*(hold-p)+5*(cmd-v)).clamp(-4, 4)*gain
                acceleration = acceleration + response*(desired-acceleration)
                v = v + .05*(acceleration+wind)
                p = p + .05*v
            index = index + 5*(~pause)
            gap = gap - blocked*((p-before)*vel).sum(1)/.85
            error = (p-data[index, :3]-shift).square().sum(1)
            reward = (-65*error - .45*(cmd-prev).square().sum(1)
                      - .03*action[:, :3].square().sum(1)
                      - .018*acceleration.square().sum(1)
                      - .025*(acceleration-old_acc).square().sum(1)
                      - 1.5*(pause != stop) - .25*stop*v.square().sum(1)
                      - 4*blocked*(.25-gap).clamp_min(0))
            batch.append((obs, action, -.5*eps.square().sum(1), self.critic(obs)[:, 0], reward))
        obs, action, logp, value, reward = [torch.stack(items) for items in zip(*batch)]
        # Treat the segment end as terminal.
        adv = torch.empty_like(reward)
        last = next_value = 0.
        for t in reversed(range(len(batch))):
            last = reward[t]+.97*next_value-value[t]+.97*.92*last
            adv[t] = last
            next_value = value[t]
        returns = value+adv
        adv = (adv-adv.mean())/(adv.std()+1e-6)
        return [x.flatten(0, 1) for x in (obs, action, logp, returns, adv)], reward.mean()

    def update(self, tracks, sigma):
        batch, reward = self.sample(tracks, sigma)
        size = len(batch[0])
        std = torch.tensor([sigma, sigma, sigma, .32], device=self.device)
        for _ in range(self.epochs):
            for ix in torch.randperm(size, device=self.device).split(8192):
                obs, action, old, target, adv = (x[ix] for x in batch)
                mean = self.actor(obs)
                logp = -.5*((mean-action)/std).square().sum(1)
                # Auxiliary margin loss keeps the discrete action learnable even
                # after exploration decays on long stretches without obstacles.
                label = 2*(obs[:, 18]+obs[:, 20])-1
                margin = (.95-label*mean[:, 3]).clamp_min(0).square().mean()
                # Center residuals around velocity feed-forward on straight
                # runs. Leave room to correct deviations and anticipate bends.
                straight = (obs[:, 9:12].norm(dim=1) < .04) & (label < 0)
                drift = (straight*mean[:, :3].square().sum(1)).mean()
                ratio = (logp-old).exp()
                policy = -torch.minimum(adv*ratio, adv*ratio.clamp(.8, 1.2)).mean()
                value = (self.critic(obs)[:, 0]-target).square().mean()
                self.opt.zero_grad()
                (policy+.5*value+.3*margin+.04*drift).backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), .5)
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.)
                self.opt.step()
        return reward.item()
