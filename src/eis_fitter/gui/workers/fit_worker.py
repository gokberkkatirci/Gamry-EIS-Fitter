"""QThread worker for ECM fitting (all methods)."""
from PyQt5.QtCore import QThread, pyqtSignal
from eis_fitter.gui.engine_bridge import get_engine, PrintCapture


class FitWorker(QThread):
    progress = pyqtSignal(str)
    result_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, freq, zreal, zimag, method, n_voigt=2,
                 peaks=None, maxiter=400, popsize=25, n_restarts=5):
        super().__init__()
        self.data = (freq, zreal, zimag)
        self.method = method  # 'fixed', 'bic', 'r2', 'manual'
        self.n_voigt = n_voigt
        self.peaks = peaks
        self.solver = {'maxiter': maxiter, 'popsize': popsize,
                       'n_restarts': n_restarts}

    def _fit(self, engine):
        """Return the fit as a dictionary, whichever method was chosen."""
        stop = self.isInterruptionRequested
        if self.method in ('bic', 'r2'):
            scan = (engine.auto_scan_voigt if self.method == 'bic'
                    else engine.auto_best_r2)
            n_voigt, best, _ = scan(*self.data, cancel=stop)
            label = (f'bic(chose {n_voigt})' if self.method == 'bic'
                     else f'auto(best-R^2, chose {n_voigt})')
            return {**best, 'n_voigt': n_voigt, 'method_label': label}

        if self.method == 'manual':
            n_voigt = len(self.peaks)
            label = f'manual-peaks(N={n_voigt})'
            fit = engine.manual_fit_eis(*self.data, self.peaks, cancel=stop,
                                        **self.solver)
        else:
            n_voigt = self.n_voigt
            label = f'fixed(N={n_voigt})'
            fit = engine.fit_eis(*self.data, n_voigt, cancel=stop, **self.solver)
        names = ('params', 'Z_fit', 'Z_base', 'voigt_list', 'metrics')
        return {**dict(zip(names, fit)), 'n_voigt': n_voigt,
                'method_label': label}

    def run(self):
        engine = get_engine()
        try:
            with PrintCapture(self.progress.emit):
                result = self._fit(engine)
            self.result_ready.emit(result)
        except engine.FitCancelled:
            pass
        except Exception as e:
            self.error_occurred.emit(str(e))
