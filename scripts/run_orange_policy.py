#!/usr/bin/env python3
"""Compatibility entry point for supervised policy inference."""
if __package__:
    from .run_policy import main
else:
    from run_policy import main

if __name__ == "__main__":
    main()
