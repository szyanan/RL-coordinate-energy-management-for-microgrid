## RL Coordinate Energy Management for Microgrid

This project was originally completed in October 2023 as part of group work for Energy Informatics course and is being uploaded now for academic review.


The code applies reinforcement learning (RL) algorithm to find optimal policies to achieve maximum cost reduction by the demand-supply control of the microgrid.
The goal is to train an agent to decide how energy can be allocated across solar, wind, generator, battery, and grid so that total operating cost is reduced while sell-back opportunities are considered.


### Collaboration and Code Attribution

This repository was developed collaboratively by me and my teammate Fredrik Ofstad. A related earlier version of the project can also be found in Fredrik's repository: [RL-Microgrid-Coordination](https://github.com/fredrikofstad/RL-Microgrid-Coordination/).

The overall microgrid reinforcement learning project, including the main system design, experimentation workflow and report, was built together as part of our group work.

Some files in this repository overlap with earlier shared group project code and are included here as part of that collaborative work.

In this version of the repository:

- `environment_v2.py`, `data_pipeline_v2.py`, `reward.py`, `main_ppo.py`, and `main_dqn.py` reflect the modular pipeline structure I developed for the refactored version of the project.
- `train.py`, `model.py`, and `plotting.py` were written with inspiration from Fredrik's earlier code and then reorganized and adapted to fit the new project structure.
- `microgrid.py` and the files under `modules/` preserve and reuse the core business and system modeling ideas from the original project implementation.

This repository therefore represents both shared group work and my own restructuring and refactoring effort on top of that foundation.



### How to Run

Run PPO training and plotting:

```bash
PYTHONPATH=. python src/main_ppo.py
```

Run DQN training and plotting:

```bash
PYTHONPATH=. python src/main_dqn.py
```

Generated models are saved in `models/` and plots are saved in `plots/`.

### References

[1] National Renewable Energy Laboratory. (2014). *Commercial and Residential Hourly Load Profiles for all TMY3 Locations in the United States* [data set]. Retrieved from https://dx.doi.org/10.25984/1788456.
