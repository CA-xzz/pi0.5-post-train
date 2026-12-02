#!/usr/bin/env python3
"""Run official LeRobot training, enforcing absolute actions across supported versions."""
from dataclasses import fields
import runpy
import sys
from lerobot.policies.pi05.configuration_pi05 import PI05Config


def training_args(arguments):
    result = []
    for arg in arguments:
        if arg.startswith('--policy.use_relative_actions='):
            if arg.split('=', 1)[1].lower() != 'false':
                raise ValueError('Piper datasets require use_relative_actions=false')
        else:
            result.append(arg)
    if 'use_relative_actions' in {field.name for field in fields(PI05Config)}:
        result.append('--policy.use_relative_actions=false')
    return result


if __name__ == '__main__':
    sys.argv = ['lerobot_train', *training_args(sys.argv[1:])]
    runpy.run_module('lerobot.scripts.lerobot_train', run_name='__main__')
