from types import SimpleNamespace
import time
import numpy as np
import pytest


@pytest.mark.parametrize('input_mode,count,manual', [('keyboard', 20, False), ('gamepad', 2, True)])
def test_collect_batches_success_without_waiting_between_episodes(config, monkeypatch, input_mode, count, manual):
    import piper_pi05.cli as cli
    import piper_pi05.visualization as visualization
    from piper_pi05.gamepad import GamepadMapper
    from piper_pi05.validator import validate_dataset
    config['teleop']['mode'] = 'eef'
    for name in config['cameras']:
        config['cameras'][name] = {'backend': 'mock', 'device': name, 'width': 64, 'height': 48, 'fps': 30}
    windows = []

    class Window:
        def __init__(self):
            self.gamepad = None
            self.recorder = None
            self.phase = 'start'
            self.number = 0
            self.started = time.monotonic()
            self.saw_saving = False
            windows.append(self)

        def use_gamepad(self, index, profile):
            self.gamepad = SimpleNamespace(mapper=GamepadMapper(profile), metadata={'profile': profile})

        def poll(self, keys):
            assert time.monotonic() - self.started < 60, self.phase
            if self.gamepad:
                self.gamepad.mapper.update(keys, np.zeros(6))
            r = self.recorder
            if self.phase == 'start':
                self.number += 1
                self.phase = 'record'
                return ['toggle_record']
            if self.phase == 'record' and r and r.episode and r.episode.count >= 2:
                assert r.writer.validated_count == 0  # No exports between episodes.
                assert r.writer.queued_count == self.number - 1
                self.phase = 'confirm'
                return ['stop']
            if self.phase == 'confirm' and not r.recording:
                self.phase = 'next'
                return ['save']
            if self.phase == 'next' and r.episode is None:
                if self.number < count:
                    assert r.last_result['state'] == 'queued'
                    self.phase = 'start'
                else:
                    self.phase = 'waiting'
                    if manual:
                        assert r.writer.queued_count == count
                        if self.gamepad:
                            return self.gamepad.mapper.update(keys, np.zeros(6), {'start'})
                        return [keys.event('down', 'f8')]
            if self.phase == 'waiting' and r.last_result and r.last_result['state'] == 'batch_saved':
                self.phase = 'done'
                return ['quit']
            return []

        def draw(self, *args, **kwargs):
            pass

        def show_state(self, frames, sample, recorder, message, task, saving=False):
            self.recorder = recorder
            if saving:
                assert not recorder.recording and recorder.episode is None
                assert not recorder.robot.armed
                self.saw_saving = True

        def close(self):
            pass

    monkeypatch.setattr(visualization, 'LocalWindow', Window)
    args = SimpleNamespace(task='Batch collection', mock=True, demo_episodes=0, input=input_mode,
                           no_startup_return=True)  # Exercise the default threshold of 20.
    assert cli.collect(args, config) == 0
    assert windows[0].phase == 'done' and windows[0].saw_saving
    assert windows[0].recorder.writer.queued_count == 0
    report = validate_dataset(config['dataset_root'])
    assert report['episodes'] == count and report['frames'] >= count * 2


def test_batch_ui_distinguishes_staged_from_validated():
    from piper_pi05.visualization import collection_status
    r = SimpleNamespace(recording=False, returning=False, episode=None,
                        last_result={'state': 'queued', 'frames': 100}, batch_size=20,
                        writer=SimpleNamespace(queued_count=7))
    status = collection_status(r)
    assert status['title'] == '已暂存，可采下一条'
    assert status['save'] == '待批量写入 7/20 条'
    assert collection_status(r, saving=True)['save'] == '正在写入并校验'
    r.writer.queued_count = 0
    r.last_result = {'state': 'batch_saved', 'episodes': 20, 'total': 29}
    assert collection_status(r)['save'] == '本批 20 条校验通过'


def test_f8_is_a_batch_action():
    from piper_pi05.teleop import KeyboardState
    assert KeyboardState().event('down', 'f8') == 'flush_batch'
