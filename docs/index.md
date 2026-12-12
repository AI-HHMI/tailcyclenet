# tailcyclenet documentation

Start with the [README](../README.md): it walks through install, training and
running a model in a few commands. These pages go deeper.

| Page | Read it when you want to |
|---|---|
| [Command reference](cli.md) | look up a command or an option, and its default |
| [Training](training.md) | train a pose model, a detector or a quality scorer, or change training settings |
| [Preparing data](data.md) | put your labels into the layout tailcyclenet reads, and check them |
| [Annotation format](annotation_format.md) | read the full specification of the dataset files |
| [Outputs](outputs.md) | understand the files `infer` writes, and load them in Python |
| [Troubleshooting](troubleshooting.md) | run on a host without a GPU or without internet, pick GPUs, or fix an error |

## Getting help from the command line

Every command prints its options and defaults:

```bash
tailcyclenet --help
tailcyclenet infer --help
```

## Quick links

- Track several animals: [Several animals](cli.md#several-animals)
- Run without a GPU: [Running without a GPU](troubleshooting.md#running-without-a-gpu)
- Use several GPUs: [Choosing GPUs](troubleshooting.md#choosing-gpus-and-using-several)
- Work offline: [No internet access](troubleshooting.md#no-internet-access)
- Resume training: [Resuming or restarting training](troubleshooting.md#resuming-or-restarting-training)
