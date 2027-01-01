from argparse import ArgumentParser
import os
import subprocess
import sys

from loguru import logger

from scripts.modeldownloader import install_deepspeed_based_on_python_version
from scripts.torch_compat import patch_torch_load


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Run the XTTS-WebUI server.")
    parser.add_argument("-hs", "--host", default="127.0.0.1", help="Host to bind")
    parser.add_argument("-p", "--port", default=8010,
                        type=int, help="Port to bind")
    parser.add_argument("-d", "--device", default="cuda", type=str,
                        help="Device that will be used, you can choose cpu or cuda")
    parser.add_argument("-sf", "--speaker_folder", default="speakers/",
                        type=str, help="The folder where you get the samples for tts")
    parser.add_argument("-o", "--output", default="output/",
                        type=str, help="Output folder")
    parser.add_argument("-l", "--language", default="Auto",
                        type=str, help="WebUI language")
    parser.add_argument("-ms", "--model-source", default="local", choices=["api", "local"],
                        help="Define the model source: 'api' for latest version from repository, api inference or 'local' for using local inference and model v2.0.2.")
    parser.add_argument("-v", "--version", default="v2.0.2", type=str,
                        help="You can specify which version of xtts to use. This version will be used everywhere in local, api and apiManual.")
    parser.add_argument("--lowvram", action='store_true',
                        help="Enable low vram mode which switches the model to RAM when not actively processing.")
    parser.add_argument("--deepspeed", action='store_true',
                        help="Enable deepspeed acceleration (optional, requires deepspeed installed).")
    parser.add_argument("--share", action='store_true',
                        help="Allows the interface to be used outside the local computer.")
    parser.add_argument("--rvc", action='store_true',
                        help="Enable RVC and OpenVoice voice conversion extensions.")
    parser.add_argument("--no-browser", action='store_true',
                        help="Do not automatically open the WebUI in a browser on startup.")
    return parser


def apply_args_to_env(args) -> None:
    os.environ['DEVICE'] = args.device
    os.environ['OUTPUT'] = args.output
    os.environ['SPEAKER'] = args.speaker_folder
    os.environ['BASE_URL'] = f"http://{args.host}:{args.port}"
    os.environ['MODEL_SOURCE'] = args.model_source
    os.environ["LOWVRAM_MODE"] = str(args.lowvram).lower()
    os.environ["DEEPSPEED"] = str(args.deepspeed).lower()
    os.environ["MODEL_VERSION"] = args.version
    os.environ["LANGUAGE"] = args.language
    os.environ["RVC_ENABLED"] = str(args.rvc).lower()


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    apply_args_to_env(args)

    # Enable PyTorch 2.6+ compatibility for legacy XTTS/RVC/Resemble checkpoints
    patch_torch_load()

    # Install RVC isolated venv only when --rvc is requested
    if args.rvc:
        os.makedirs("rvc", exist_ok=True)
        if not os.path.exists("venv/rvc_venv"):
            logger.info("Installing RVC and OpenVoice libraries...")
            subprocess.run([sys.executable, "scripts/install_rvc_venv.py"], check=False)
            logger.info("RVC and OpenVoice installation is complete")

    # DeepSpeed is strictly optional: only attempt install when --deepspeed is passed
    if args.deepspeed:
        install_deepspeed_based_on_python_version()

    from xtts_webui import demo
    demo.launch(
        share=args.share,
        inbrowser=not args.no_browser,
        server_name=args.host,
        server_port=args.port,
    )


if __name__ == "__main__":
    main()
