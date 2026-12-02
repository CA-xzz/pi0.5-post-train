from types import SimpleNamespace as NS
import pytest
from piper_pi05.visualization import collection_status, LocalWindow
from piper_pi05.ui_text import chinese


def test_status_separates_recording_pending_saving_and_saved():
    r = NS(recording=False, returning=False, episode=None, last_result=None)
    assert collection_status(r)['title'] == '准备就绪'
    r.recording = True
    r.episode = NS(count=200)
    assert collection_status(r)['record'] == '正在录制'
    assert collection_status(r)['save'] == '尚未保存'
    r.recording = False
    r.returning = True
    assert collection_status(r)['title'] == '自动回位中'
    assert collection_status(r)['record'] == '未在录制'
    r.returning = False
    assert collection_status(r)['title'] == '录制结束，待保存'
    assert collection_status(r, saving=True)['title'] == '保存中，请稍候'
    r.last_result = {'state': 'saved', 'index': 0, 'frames': 200}
    r.episode = None
    assert collection_status(r)['title'] == '保存成功'
    assert collection_status(r)['save'] == '第 1 条已保存'
    assert collection_status(r)['frames'] == 200
    # A focus-loss hint must not erase the fact that export succeeded.
    assert collection_status(r, message='Stopped.')['title'] == '保存成功'
    r.last_result = {'state': 'discarded', 'frames': 200}
    assert collection_status(r)['title'] == '片段已丢弃'
    assert collection_status(r, message='CONTROL ERROR: fault')['title'] == '异常停止'


@pytest.mark.parametrize('message', [
    'CONTROL ERROR: Arm left CAN command mode',
    "CONTROL ERROR: Abnormal arm status: {'ctrl_mode': 0, 'arm_status': 1, 'err_code': 0}",
    'image2: stale image (0.200s)',
    'Saved and validated episode 0. Press N for next episode.',
])
def test_chinese_user_messages(message):
    translated = chinese(message)
    assert any('\u4e00' <= c <= '\u9fff' for c in translated)
    assert 'CONTROL ERROR' not in translated and 'episode' not in translated


def test_chinese_font_and_wrapping(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    window = LocalWindow()
    try:
        assert all(m is not None for m in window.font.metrics('录制中保存成功自动回位夹爪已闭合'))
        lines = list(window._wrap('正在保存并校验数据，请等待完成。' * 12, 1104))
        assert len(lines) > 1
        assert all(window.font.size(line)[0] <= 1104 for line in lines)
    finally:
        window.close()
