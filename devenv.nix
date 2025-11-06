{ pkgs, lib, config, inputs, ... }:

{
  # https://devenv.sh/basics/
  env.GREET = "devenv";

  languages.python.enable = true;
  languages.python.version = "3.11";
  # provide uv and opt-in to automatic uv sync on env init
  languages.python.venv.enable = true;
  languages.python.uv.package = pkgs.uv;
  languages.python.uv.enable = true;
  languages.python.uv.sync.enable = true;

  packages = [
    pkgs.git
    pkgs.gcc
    pkgs.cmake
    # pkgs.pkgconf
    pkgs.openssl
    pkgs.mujoco             # MuJoCo system package from nixpkgs
    pkgs.cudaPackages.cudatoolkit  # optional, only if you need CUDA toolchain for builds
    pkgs.ffmpeg
  ];

  env = {
    PYTHONPATH = "./src";
  };

  # https://devenv.sh/languages/
  # languages.rust.enable = true;

  # https://devenv.sh/processes/
  # processes.cargo-watch.exec = "cargo-watch";

  # https://devenv.sh/services/
  # services.postgres.enable = true;

  # https://devenv.sh/scripts/
  scripts.hello.exec = ''
    echo hello from $GREET
  '';

  enterShell = ''
    hello
    git --version
  '';

  # https://devenv.sh/tasks/
  # tasks = {
  #   "myproj:setup".exec = "mytool build";
  #   "devenv:enterShell".after = [ "myproj:setup" ];
  # };

  # https://devenv.sh/tests/
  enterTest = ''
    echo "Running tests"
    git --version | grep --color=auto "${pkgs.git.version}"
  '';

  # https://devenv.sh/git-hooks/
  # git-hooks.hooks.shellcheck.enable = true;

  # See full reference at https://devenv.sh/reference/options/
}
