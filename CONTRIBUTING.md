# Contributing to FreshView

Start from the reviewed integration branch or current main. Create a branch for your changes and follow the [setup guide](README.md). The Git checkout includes the four trained inference weights and demo photos. Training datasets, virtual environments and local benchmarks belong in the ignored directories.

Before submitting a change, run the tests, the default apple demo, and the spoiled eggplant demo. A change to recognition or selection thresholds also needs the full nine-food and TR-6 comparisons in the [reproduction guide](START_HERE.md). When changing an interface, check both the browser and command-line entries. Model checkpoints are tied to their manifest hashes.

Review the staged diff, commit to your branch and open a pull request targeting main. Keep the class submission ZIP and private credentials out of Git. [Teammate setup](docs/team_member_2_onboarding.md)
