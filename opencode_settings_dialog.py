"""Configure the OpenCode CLI that owns each file translation session."""
import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox

from llm_target import opencode_target
from ui_kit import ActionBar, FieldGrid


class OpenCodeSettingsDialog(tk.Toplevel):
    def __init__(self, parent, config_manager, on_change):
        super().__init__(parent)
        self.title('OpenCode 連線設定')
        self.transient(parent.winfo_toplevel())
        self._config = config_manager
        self._on_change = on_change
        self._results = queue.Queue()
        self._busy = False
        self._vars = {}
        self._poll_id = None
        self.configure(padx=16, pady=16)
        self.columnconfigure(0, weight=1)
        grid = FieldGrid(self, label_width=18)
        grid.grid(row=0, column=0, sticky='ew')
        fields = (
            ('executable', 'OpenCode CLI 執行檔', 'opencode'),
            ('model', 'Provider / Model', ''),
            ('timeout_seconds', '每檔案逾時 (秒)', '1800'),
        )
        for key, label, default in fields:
            var = tk.StringVar(value=str(config_manager.get('llm.opencode.' + key, default)))
            self._vars[key] = var
            cell = grid.add(label)
            if key == 'model':
                self._models = ttk.Combobox(cell, textvariable=var, state='normal', width=48)
                self._models.pack(fill='x')
            else:
                ttk.Entry(cell, textvariable=var, width=48).pack(fill='x')
        ttk.Label(self, wraplength=540, justify='left', text=(
            '每個檔案以完整大 batch 一次交入 OpenCode CLI session，唔逐句翻譯。'
            'App 本地驗證時間軸及完整性，唔額外叫模型檢查；CLI 工具回合仍可能佔用請求次數。\n'
            '請先在 OpenCode 完成模型登入。無需啟動 server 或填寫 API URL。'
            '支援 .exe；Windows pnpm wrapper 會自動解析到執行檔。'
        )).grid(row=1, column=0, sticky='w', pady=10)
        self._status = ttk.Label(self, text='CLI 檢查及模型清單不會進行翻譯推理。', wraplength=540)
        self._status.grid(row=2, column=0, sticky='w')
        buttons = ttk.Frame(self)
        buttons.grid(row=3, column=0, sticky='ew', pady=8)
        self._test_button = ttk.Button(buttons, text='檢查 CLI', command=self._test)
        self._test_button.pack(side='left')
        self._models_button = ttk.Button(buttons, text='更新模型清單', command=self._refresh_models)
        self._models_button.pack(side='left', padx=8)
        actions = ActionBar(self)
        actions.grid(row=4, column=0, sticky='ew')
        actions.secondary('關閉', self._close)
        actions.primary('儲存', self._save)
        self.protocol('WM_DELETE_WINDOW', self._close)
        self.grab_set()
        self._poll_id = self.after(100, self._poll)

    def _snapshot(self):
        values = {key: var.get().strip() for key, var in self._vars.items()}
        values['timeout_seconds'] = int(values['timeout_seconds'])
        if values['timeout_seconds'] <= 0:
            raise ValueError('逾時秒數必須大於零。')
        if not values['executable']:
            raise ValueError('請指定 OpenCode CLI。')
        return values

    def _target(self, values):
        class Snapshot:
            def get(_, key, default=None):
                return values.get(key.removeprefix('llm.opencode.'), default)
        return opencode_target(Snapshot())

    def _save(self):
        try:
            values = self._snapshot()
            if not values['model'] or '/' not in values['model']:
                raise ValueError('請指定 provider/model。')
        except ValueError as error:
            messagebox.showwarning('設定不完整', str(error), parent=self)
            return
        except Exception as error:
            messagebox.showwarning('設定不完整', str(error), parent=self)
            return
        for key, value in values.items():
            self._config.set('llm.opencode.' + key, value)
        self._on_change()
        self._status.config(text='設定已儲存。')

    def _test(self):
        self._start_check(False)

    def _refresh_models(self):
        self._start_check(True)

    def _start_check(self, list_only):
        if self._busy:
            return
        try:
            values = self._snapshot()
            if list_only and not values['model']:
                values['model'] = 'placeholder/placeholder'
            target = self._target(values)
        except (ValueError, TypeError) as error:
            self._status.config(text=str(error))
            return
        self._busy = True
        self._test_button.state(('disabled',))
        self._models_button.state(('disabled',))
        self._status.config(text='檢查 OpenCode CLI…')
        def work():
            try:
                from translation.opencode_session import inspect_cli, list_models
                if list_only:
                    models = list_models(target)
                    self._results.put((models, f'找到 {len(models)} 個模型；可手動填寫 provider/model#variant。'))
                else:
                    version = inspect_cli(target)
                    self._results.put((None, f'{version}：CLI session 功能可用。'))
            except Exception as error:
                detail = str(error) if isinstance(error, (ValueError, RuntimeError)) else type(error).__name__
                self._results.put((None, 'CLI 檢查失敗：' + detail))
        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            models, status = self._results.get_nowait()
            if models is not None:
                self._models['values'] = models
            self._status.config(text=status)
            self._busy = False
            self._test_button.state(('!disabled',))
            self._models_button.state(('!disabled',))
        except queue.Empty:
            pass
        self._poll_id = self.after(100, self._poll)

    def _close(self):
        if self._poll_id is not None:
            self.after_cancel(self._poll_id)
        self.grab_release()
        self.destroy()
