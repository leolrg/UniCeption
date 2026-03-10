import argparse
import os

import torch
import yaml


TEMP_FOLDER = "temp_download"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert from training checkpoint to inference checkpoint"
    )
    parser.add_argument(
        "--run_folder",
        type=str,
        default="",
        help="Run folder on the remote server",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to the output checkpoint",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help=(
            "Path to the checkpoint that we want to convert. If not specified, "
            "the latest checkpoint in the run folder will be used."
        ),
    )
    return parser.parse_args()


def resolve_checkpoint_path(run_folder, ckpt):
    if ckpt is None:
        print("load from checkpoints_step")
        return os.path.join(run_folder, "checkpoints_step", "last.ckpt")

    print("load from checkpoints_epoch")
    return os.path.join(
        run_folder,
        "checkpoints_epoch",
        f"checkpoint-epoch={int(ckpt):03d}.ckpt",
    )


def main():
    args = parse_args()
    args.ckpt = resolve_checkpoint_path(args.run_folder, args.ckpt)

    remote_checkpoint_path = args.ckpt
    remote_config_path = os.path.join(args.run_folder, "config.yaml")

    print(f"Downloading checkpoint from {remote_checkpoint_path}")
    print(f"Downloading config from {remote_config_path}")

    os.makedirs(TEMP_FOLDER, exist_ok=True)

    try:
        machine_str = "leolrg@bridges2.psc.edu:" if "inf" not in args.run_folder else ""

        ret1 = os.system(
            f"rsync -ahP {machine_str}{remote_checkpoint_path} "
            f"{TEMP_FOLDER}/checkpoint.ckpt"
        )
        ret2 = os.system(
            f"rsync -ahP {machine_str}{remote_config_path} "
            f"{TEMP_FOLDER}/config.yaml"
        )

        assert ret1 == 0, "Failed to download checkpoint"
        assert ret2 == 0, "Failed to download config"

        print("Downloaded checkpoint and config")

        ckpt = torch.load(
            os.path.join(TEMP_FOLDER, "checkpoint.ckpt"),
            map_location="cpu",
        )

        with open(os.path.join(TEMP_FOLDER, "config.yaml"), "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

        model_state_dict = {k[6:]: v for k, v in ckpt["state_dict"].items()}
        model_args = config["model"]["model_args"]

        new_ckpt = {
            "model": model_state_dict,
            "model_args": model_args,
            "train_resolution": eval(config["dataset"]["resolution_train"]),
        }

        torch.save(new_ckpt, args.output)

        os.system(f"rm {os.path.join(TEMP_FOLDER, 'checkpoint.ckpt')}")
        os.system(f"rm {os.path.join(TEMP_FOLDER, 'config.yaml')}")
        print("Deleted downloaded checkpoint")
    except Exception as e:
        print(f"Failed to download the checkpoint and config: {e}")


if __name__ == "__main__":
    main()
