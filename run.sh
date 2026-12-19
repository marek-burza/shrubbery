#!/bin/sh

ENVIRONMENT_FILE=
if [ -f .env ]; then
  ENVIRONMENT_FILE=--env-file=.env
fi

NETWORK=host
if [ -n "$ABLITERATED" ]; then
  NETWORK=none
fi

TTY=
if [ -t 0 ]; then
  TTY=-t
fi

podman run \
  -i $TTY \
  --rm \
  --pull=always \
  -e ABLITERATED \
  --network $NETWORK \
  --userns=keep-id \
  --device nvidia.com/gpu=all \
  $ENVIRONMENT_FILE \
  --shm-size=$(free -b | awk '/^Mem:/{print $2}') \
  -e PULSE_SERVER=unix:/run/user/$(id -u)/pulse/native \
  -e PIPEWIRE_REMOTE=/run/user/$(id -u)/pipewire-0 \
  -v /run/user/$(id -u)/pulse/native:/run/user/$(id -u)/pulse/native \
  -v /run/user/$(id -u)/pipewire-0:/run/user/$(id -u)/pipewire-0 \
  -v $HOME/.cache/huggingface:/home/user/.cache/huggingface \
  -v $HOME/.claude.json:/home/user/.claude.json \
  -v $HOME/.claude:/home/user/.claude \
  -v $HOME/.config/anthropic:/home/user/.config/anthropic \
  -v $HOME/.config/opencode:/home/user/.config/opencode \
  -v $HOME/.hermes:/home/user/.hermes \
  -v $PWD:/home/user/workspace \
  -w /home/user/workspace \
  --entrypoint /bin/bash \
  ghcr.io/marek-burza/shrubbery:latest \
  "$@"
STATUS=$?

podman system prune -f --volumes
uv cache clean

exit $STATUS
