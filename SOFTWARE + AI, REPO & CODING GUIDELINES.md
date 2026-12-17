Conventions and Guidelines for the github repository:

**IN CASE OF ANY DOUBTS WHEN FOLLOWING ANYTHING, ASK BEFORE ACTING**

Git Basics:

- **DO NOT** remove anything from gitignore or any of the git related folders, especially if you do not know what they do. If you need something, ask whoever the responsible for the repository is.
- **DO NOT** add dead code or files. If it is in the repository, it should be used or have a clear purpose. if it does not have a purpose/use now but will have in the future, merge it in the future.
- **DO NOT** merge AI slop to the repository. Using AI for efficiency, optimizations, refactors, restructures etc. is welcomed and encouraged, however remember that the code is still your responsability, and you should know what it does, and explain it.
- **DO NOT** push binary files, zip files, debug logs, local environments, local IDE configuration files or anything of that nature to the repository, it should only contain executable code and lightweight required files.
- **AVOID** adding new library requirements unless necessary and agreed upon with everyone.
- **AVOID** sharing a branch between two people, if this ever seems necessary, there is something wrong with the feature.
- **DO NOT PUSH** Credentials or API keys to the repository, it is public, people will steal it.

Git Branching and merging:

- main is the stable branch, it should **ALWAYS** contain a clean, organized and working version of the code.
- For each feature/work/experiment being done, make your own branch from main.
- Aim to make features small and self contained, as to make merging it **EASIER**. Try to merge things as soon as possible as to avoid having everyone moving to that branch instead.
- When ready to merge, pull the latest version of main, rebase your branch onto it, and open a pull request (PR). **IF YOU DON’T KNOW HOW TO DO IT, ASK.**
    - The repository will execute automatic regression tests upon opening of PR, if it detects that something broke in your changes, it is your responsability to fix it, as nothing should break main
    - It is your responsability to test your new changes, or modify existing tests to fit the new behavior, as well as ensure code coverage is at least over 90%
    - The PR name should follow the following convention, as when merging, all of the commits are going to be squashed into a single commit with the name of the PR and pushed into main
        - [{AREA}-{V}] {Description} ; where AREA is what your changes touched, V is what was the nature of the merge, and Description is a brief descriptor of the changes
            - AREA: ARGO, AI, SIMULATION, INTEGRATION
            - V: 0-Major feature ; 1-Small feature ; 2-Bug fix
        - Ex: “[ARGO-0] Restructuring, Cleanup”
        - Ex: “[SIMULATION-1] Make environment multithreaded”
        - Ex: “[AI-0] SAC implementation”
        - This may seem useless, but is necessary to keep main organized, and makes it easier to find who to talk and what was the context when needing to understand code
    - The PR should be reviewed and approved by at least one other person, but responsability is still all yours.

General coding guidelines:

- The repository is configured with a formatter and a strict linter, **DO NOT** modify them, they are there to guarantee code standards. If the linter looks at your code and sees an error, you will have to fix it, otherwise merging will be blocked.
    - If any other language other than python is to be introduced, tell whoever is responsible at the moment, as a linter and formatter has to be setup for that language as well.
    - Type annotations are **NOT OPTIONAL**, the linter will complain if you do not add type annotations to your code. They are essential to making the code easy to navigate and understand. **AVOID** using the **A**ny type as much as possible.
- Comments, variable names, etc should all be in **ENGLISH**
- **NO ABSOLUTE PATHS** or **LOCAL DEPENDENCIES** in the code, you are not the only one sharing the repository
- The repository follows PEP-8 convention, aimed at making code as readable as possible
    - File and module names are all snake_case
    - Classes are all PascalCase
    - Functions, Methods, arguments, local variables are all snake_case, with exceptions made for mathematical notation to improve readability (Ex: Kp, Kv, R, V etc..).
    - Module level constants: UPPER_CASE
    - All testing files should begin with test_

ML & AI guidelines

- Each training should be easily reproduceable by a single yaml configuration file, passed to the train.py script, together with its command line parameters. The training loop for RL should be the same regardless of the model or techniques used, so the configuration should define the whole experiment, as to reduce places where things can change. **THIS ALSO MEANS THAT DEFAULT PARAMETERS SHOULD NOT BE CHANGED,** unless it is well understood that previous trainings are not relevant.
- Jupyter notebook is to be used only for exploration/prototyping, it is not reliable for multithread/multiprocess workloads, and adds extra overhead.
- You are welcomed to setup your local virtual python environment to run code completion and linting, however everything should also be executable through the Docker container. This is necessary both for standardizing the environment across different machines, architectures and operating systems, as well as for future cloud/cluster trainings.
    - To run the Docker container, there is a script already ready to spin it up called run_container.sh, executing it as is will create and build the docker image, and land you in an interactive Docker session, with a volume mounted on the ml_training folder, from where you can execute code as if it was your machine.
- Whenever a training is started, it should report its logs and artifacts to a Databricks workspace through MLFlow. This makes it much easier to share and track trainings, visualize progress graphs, and store organized trained models/configuration files for future use. Databricks Configuration Guide
- After a training finishes or is interrupted, it saves the model weights and a snap of the state both locally, and uploads it as artifacts to databricks. This can then be used with the evaluation.py script to execute a simulation of the policy.