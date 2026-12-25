import time
import sys
import threading

import pytest

pytest.importorskip("PyQt5")
from eis_fitter import engine
from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import QApplication, QMessageBox

from eis_fitter.gui.engine_bridge import PrintCapture, get_engine
from eis_fitter.gui.main_window import MainWindow
from eis_fitter.gui.workers.drt_worker import DRTWorker
from eis_fitter.gui.workers.fit_worker import FitWorker
from eis_fitter.gui.workers.kk_worker import KKWorker


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope,
                      str(tmp_path_factory.mktemp("settings")))
    instance = QApplication.instance() or QApplication([])
    yield instance


def wait_until(app, condition, seconds=60):
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail("Timed out")
        app.processEvents()
        time.sleep(0.01)


def finish_worker(app, worker):
    results, errors = [], []
    worker.result_ready.connect(results.append)
    worker.error_occurred.connect(errors.append)
    worker.start()
    deadline = time.monotonic() + 60
    while worker.isRunning() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    if worker.isRunning():
        worker.requestInterruption()
        worker.wait()
        pytest.fail("Worker exceeded 60 seconds")
    worker.wait()
    app.processEvents()
    assert not errors, errors
    assert len(results) == 1
    return results[0]


def test_workers_controls_plots_exports(app, tmp_path, monkeypatch, spectrum, dta_factory):
    monkeypatch.chdir(tmp_path)
    def unexpected_dialog(*args):
        pytest.fail(str(args))

    monkeypatch.setattr(QMessageBox, "critical", unexpected_dialog)
    monkeypatch.setattr(QMessageBox, "warning", unexpected_dialog)
    assert get_engine() is engine
    window = MainWindow()
    window.show()
    app.processEvents()
    try:
        window._on_file_selected(str(dta_factory()))
        assert window.state.has_raw_data()
        window.state.freq_sel, window.state.zreal_sel, window.state.zimag_sel = spectrum
        window.state.save_dir = str(tmp_path / "exports")
        frequency, real, imag = spectrum
        window.state.freq_drt = frequency
        window.state.zreal_drt = real
        window.state.zimag_drt = imag
        kk = finish_worker(app, KKWorker(*spectrum))
        window._on_kk_complete(kk)
        fit = finish_worker(app, FitWorker(*spectrum, "fixed", n_voigt=1,
                                          maxiter=180, popsize=10, n_restarts=1))
        window._on_fit_complete(fit)
        window._export_all()
        assert window.state.has_fit_results()
        emitted = []
        window.drt_controls.run_drt.connect(emitted.append)
        window.drt_controls.lambda_combo.setCurrentText("custom")
        window.drt_controls._on_run_clicked()
        drt = finish_worker(app, DRTWorker(*spectrum, emitted[0]))
        window._on_drt_complete(drt)
        assert window.state.has_drt_results()
        # Exports follow the most recently completed analysis, retaining both.
        assert window.state.has_fit_results()
        window._export_all()
        app.processEvents()
        output = list((tmp_path / "exports").iterdir())
        assert {path.suffix for path in output} >= {".csv", ".txt", ".png"}
        assert any("DRT" in path.name and path.suffix == ".png" for path in output)
        assert all(path.stat().st_size > 0 for path in output)
        for canvas in (window.ecm_results_tab.canvas_widget,
                       window.drt_results_tab.canvas_widget):
            canvas.canvas.draw()
        from eis_fitter.gui.theme import ThemeManager
        for theme in ("dark", "light"):
            ThemeManager.instance().set_theme(theme, save=False)
            window.ecm_results_tab.update_plot(
                frequency, real, imag, fit["Z_fit"], fit["Z_base"],
                fit["voigt_list"], fit["params"], 1, fit["metrics"], "negative", kk)
            window.drt_results_tab.update_plot(frequency, real, imag, drt, "negative")
            app.processEvents()
    finally:
        window.close()
        app.processEvents()


def test_captured_output_stays_in_its_thread(capsys):
    main_lines, worker_lines = [], []
    inside, leave = threading.Event(), threading.Event()

    def work():
        with PrintCapture(worker_lines.append):
            print("\x1b[1mfrom worker\x1b[0m")
            inside.set()
            leave.wait(10)

    before = sys.stdout
    thread = threading.Thread(target=work)
    with PrintCapture(main_lines.append):
        thread.start()
        inside.wait(10)
        print("from main")
    print("not captured")
    leave.set()
    thread.join()
    assert main_lines == ["from main"]
    assert worker_lines == ["from worker"]
    assert "not captured" in capsys.readouterr().out
    assert sys.stdout is before


def test_stopping_and_changing_the_selection(app, tmp_path, monkeypatch, dta_factory):
    """The whole path through the window, including Stop during a scan."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(str(args)))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(str(args)))
    window = MainWindow()
    window.show()
    try:
        window.state.save_dir = str(tmp_path / "exports")
        window._on_file_selected(str(dta_factory()))
        window.freq_selector_tab._use_all()
        wait_until(app, lambda: window.state.kk_result is not None)

        # Stop: the interface is free at once, the thread ends by itself
        window._on_run_fit({"method": "r2"})
        worker = window._fit_worker
        assert not window.fitting_controls.btn_run.isEnabled()
        window._on_stop_fit()
        assert window.fitting_controls.btn_run.isEnabled()
        wait_until(app, lambda: worker not in window._retired_workers)
        assert not window.state.has_fit_results()

        window._on_run_fit({"method": "fixed", "n_voigt": 1})
        wait_until(app, window.state.has_fit_results)
        assert window.state.fit_params[2] == pytest.approx(8, abs=1e-3)
        assert len(list((tmp_path / "exports").glob("input_*_1.*"))) == 3

        # A new range discards results that belong to the old one
        mask = window.state.freq_filtered < 100
        window._on_freq_selected(mask)
        assert not window.state.has_fit_results()
        assert not window.export_controls.btn_all.isEnabled()
        wait_until(app, lambda: window.state.kk_result is not None)

        window.freq_selector_tab.inductive_check.setChecked(True)
        assert not window.state.has_selected_data()
        window.freq_selector_tab._use_all()
        window.drt_controls._on_run_clicked()
        wait_until(app, window.state.has_drt_results)
        assert window.state.drt_result["R_pol"] == pytest.approx(8, rel=0.05)

        # Loading a file again continues the numbering
        window._on_file_selected(str(tmp_path / "input.DTA"))
        assert window.state.fit_count == 2
    finally:
        window.close()
        app.processEvents()
