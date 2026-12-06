"""
Configuration Manager Module

Provides comprehensive configuration management with JSON persistence,
nested key access, validation, and default config merging.
"""

import json
import copy
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from asr_target import (
    ASR_BACKENDS,
    RESPONSE_FORMATS,
    SECRET_FIELDS as ASR_SECRET_FIELDS,
    TIMESTAMP_MODES,
    UPLOAD_FORMATS,
    default_qwen3_asr_dict,
)
from server_backend import DEFAULT_BACKEND, FIT_MODES, NPU_MODES, SERVER_BACKENDS
from utils.atomic_io import atomic_write_text


# Default configuration structure
DEFAULT_CONFIG = {
    'server': {
        # 'llama_cpp' | 'inferzero'. Per-machine: each config.json names the
        # local engine that machine runs. Default keeps the historical path.
        'backend': DEFAULT_BACKEND,
        'port': 8080,
        'host': '127.0.0.1',
        'gpu_layers': 99,
        'context_size': 16384,
        'batch_size': 512,
        'threads': -1,
        'parallel': 3,
        'flash_attn': True,
        'cont_batching': True,
        'cache_type_k': 'q8_0',
        'cache_type_v': 'q8_0',
        'dflash_enabled': False,
        'dflash_model_path': '',
        'dflash_n_max': 6,
        'dflash_gpu_layers': 'all',
        'dflash_device': 'Vulkan0',
        'mmproj_path': '',
        # Translation requests ask the local model to answer without a
        # reasoning block. Qwen3.5/Gemma 4 think by default, which costs
        # hundreds of tokens before the first translated line.
        'disable_thinking': False,
        # inferzero-only switches. llama.cpp ignores them.
        'inferzero': {
            'gpus': 1,
            'fit': 'auto',
            'budget_gb': 0.0,
            'fast': False,
            'npu': '',
            'expert_cache_gb': 0.0,
            'prefix_cache_gb': 0.0,
            'no_prefix_cache': False,
            'extra_args': [],
        },
    },
    # Where the llama.cpp build and models live. These were literals in
    # llama_manager.__init__ ("D:\\AI\\llama\\llama.cpp"), which meant the one
    # setting the app cannot start without was the only setting not
    # configurable. Empty means no explicit path has been selected; path
    # resolution and user guidance belong to the application.
    'paths': {
        'base_dir': '',
        'runtime_dir': '',
        'model_dir': '',
        'server_exe': '',
        'inferzero_exe': '',
        'ffmpeg': '',
        'ffprobe': '',
    },
    'ui': {
        # 'dark' | 'light'. Dark by default: the runs this tool starts are long
        # and checked by glance, usually with the monitor as the main light.
        'theme': 'dark',
        # Tk has no prefers-reduced-motion, so the run spinner's animation is
        # opt-out here instead.
        'reduce_motion': False,
        'auto_scroll': True,
        'notify_on_complete': True,
        'font_scale': 1.0,
        'last_model': '',
        'last_source_lang': 'auto',
        'last_target_lang': 'zh-tw',
        'context_mode': 'none'
    },
    'asr_server': {
        # '' follows server.backend; 'llama_cpp' | 'inferzero' overrides it.
        'backend': '',
        'port': 8081,
        'host': '127.0.0.1',
        'model_path': '',
        'mmproj_path': '',
        'device': 'Vulkan0',
        'gpu_layers': 99,
        'context_size': 4096,
        'batch_size': 512,
        'flash_attn': True,
        'model_alias': 'qwen3-asr',
        'asr_slots': 1,
        'inferzero_extra_args': [],
        'mode': 'local_server',
    },
    'translation': {
        'enabled': False,
        'source_lang': 'auto',
        'target_lang': 'en',
        'provider': 'mock'
    },
    'whisper': {
        'cli_path': '',
        'model_dir': '',
        'last_model': '',
        'language': 'auto',
        'threads': 8,
        'chunk_long_audio': False,
        'download_dir': '',
        'backend': 'whisper_cli',
        'output_format': 'srt',
        'qwen3_asr': default_qwen3_asr_dict(),
    },
    # Where translation LLM requests go. `local` is the llama-server this app
    # launches; `remote` is a saved OpenAI-compatible profile. Profiles never
    # carry the key itself — only the name of the environment variable to read
    # it from (see llm_target.py).
    'llm': {
        'mode': 'local',
        'active_profile_id': '',
        'profiles': [],
    }
}


class ConfigManager:
    """
    Manages application configuration with JSON persistence.

    Features:
    - Load/save JSON configuration files
    - Nested key access with dot notation (e.g., 'server.port')
    - Auto-save functionality
    - Default config merging
    - Translation config section management via generic get/set
    - Config validation
    - Thread-safe operations
    """

    def __init__(self, config_path: str = 'config.json',
                 default_config: Optional[dict] = None,
                 legacy_paths: Optional[List[str]] = None):
        """
        Initialize ConfigManager.

        Args:
            config_path: Path to configuration file (default: 'config.json')
            default_config: Custom default config (optional, uses DEFAULT_CONFIG if None)
            legacy_paths: Optional read-only config locations to import once when
                ``config_path`` does not exist.
        """
        self.config_path = Path(config_path)
        self.default_config = default_config if default_config is not None else copy.deepcopy(DEFAULT_CONFIG)
        self.legacy_paths = tuple(Path(path) for path in (legacy_paths or ()))
        self._config: Dict[str, Any] = {}
        self._lock = threading.RLock()
        self.last_load_error: Optional[str] = None

    def load(self) -> Dict[str, Any]:
        """
        Load configuration from file.

        Creates the file with defaults if missing.
        Merges user config with default config.

        Returns:
            Loaded and merged configuration dictionary

        Raises:
            json.JSONDecodeError: If file contains invalid JSON
            ValueError: If file content is invalid
        """
        with self._lock:
            # Create parent directories if they don't exist
            self.config_path.parent.mkdir(parents=True, exist_ok=True)

            # Import a pre-user-data config once.  The source is never written
            # back, so bundled resources stay read-only and upgrades preserve
            # the user's settings in the writable data directory.
            if not self.config_path.exists():
                for legacy_path in self.legacy_paths:
                    if legacy_path == self.config_path or not legacy_path.is_file():
                        continue
                    try:
                        legacy_text = legacy_path.read_text(encoding='utf-8')
                        # Validate before copying: a corrupt legacy file must
                        # not be installed as the new writable config and then
                        # make the next load fail.
                        json.loads(legacy_text)
                        atomic_write_text(self.config_path, legacy_text)
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                        # A read-only or incomplete legacy file should not
                        # prevent first launch; defaults are still usable.
                        pass
                    if self.config_path.exists():
                        break

            # If file doesn't exist, create it with defaults
            if not self.config_path.exists():
                self._config = copy.deepcopy(self.default_config)
                self._save_to_file(self._config)
                return self._config

            # Load existing file
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    loaded_config = json.load(f)
            except json.JSONDecodeError as e:
                raise json.JSONDecodeError(
                    f"Invalid JSON in config file {self.config_path}: {e.msg}",
                    e.doc, e.pos
                )

            # Ensure loaded config is a dictionary
            if not isinstance(loaded_config, dict):
                raise ValueError(f"Config file must contain a JSON object, got {type(loaded_config).__name__}")

            # Merge with defaults
            self._config = self._merge_configs(loaded_config, self.default_config)

            return self._config

    def load_recovering(self) -> Dict[str, Any]:
        """Load config, replacing an unreadable file with defaults.

        An invalid config.json must not prevent the application from starting.
        The bad file is preserved beside the new one for inspection, and the
        defaults are written atomically so the next start is clean.
        """
        try:
            self.last_load_error = None
            return self.load()
        except (json.JSONDecodeError, ValueError, OSError) as error:
            self.last_load_error = f"{type(error).__name__}: {error}"
            try:
                backup = self.config_path.with_name(
                    f"{self.config_path.name}.broken-{int(time.time())}")
                if self.config_path.exists():
                    self.config_path.replace(backup)
            except OSError:
                pass
            with self._lock:
                self._config = copy.deepcopy(self.default_config)
                try:
                    self._save_to_file(self._config)
                except OSError:
                    # The application can still run from the in-memory
                    # defaults; the next successful save will retry.
                    pass
                return self._config

    def save(self, config: Dict[str, Any]) -> None:
        """
        Save configuration to file.

        Args:
            config: Configuration dictionary to save
        """
        with self._lock:
            self._config = copy.deepcopy(config)
            self._save_to_file(self._config)

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a configuration value by key.

        Supports nested keys using dot notation (e.g., 'server.port').
        If nested path fails, tries exact key match to support keys with dots.

        Args:
            key: Configuration key (supports dot notation for nested access)
            default: Default value to return if key is not found

        Returns:
            Configuration value or default if not found
        """
        # Load config if not already loaded
        if not self._config:
            try:
                self.load()
            except (json.JSONDecodeError, ValueError):
                # If loading fails, work with defaults
                self._config = copy.deepcopy(self.default_config)

        # Try nested path first
        if '.' in key:
            value = self._config
            keys = key.split('.')
            for k in keys:
                if isinstance(value, dict) and k in value:
                    value = value[k]
                else:
                    # Nested path failed, try exact match
                    return self._config.get(key, default)
            return value

        # Simple key lookup
        return self._config.get(key, default)

    def _set_nested(self, key: str, value: Any) -> None:
        """Set one dotted key in the in-memory config. Caller holds the lock."""
        keys = key.split('.')
        current = self._config

        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            elif not isinstance(current[k], dict):
                current[k] = {}
            current = current[k]

        current[keys[-1]] = value

    def set(self, key: str, value: Any, auto_save: bool = True) -> None:
        """
        Set a configuration value by key.

        Supports nested keys using dot notation (e.g., 'server.port').
        Creates nested structure if it doesn't exist.

        Args:
            key: Configuration key (supports dot notation for nested access)
            value: Value to set
            auto_save: If True, automatically save to file after setting
        """
        with self._lock:
            # Load config if not already loaded
            if not self._config:
                self.load()
            self._set_nested(key, value)
            if auto_save:
                self._save_to_file(self._config)

    def set_many(self, values: Dict[str, Any], auto_save: bool = True) -> None:
        """Set several dotted keys and write the file at most once.

        Startup paths set a dozen related values (server parameters, all manga
        fields). Calling set() for each rewrites and fsyncs the whole config
        every time, which is noticeable on Windows.
        """
        with self._lock:
            if not self._config:
                self.load()
            for key, value in values.items():
                self._set_nested(key, value)
            if auto_save:
                self._save_to_file(self._config)

    def validate(self) -> List[str]:
        """
        Validate the current configuration.

        Returns a list of validation error messages.
        Empty list means configuration is valid.

        Returns:
            List of validation error messages (empty if valid)
        """
        errors = []

        # Load config if not already loaded
        if not self._config:
            try:
                self.load()
            except (json.JSONDecodeError, ValueError):
                return ["Unable to load configuration file"]

        # Validate required sections exist
        if 'server' not in self._config:
            errors.append("Missing required section: 'server'")
        elif not isinstance(self._config['server'], dict):
            errors.append("'server' must be an object")
        else:
            server_config = self._config['server']

            # Validate server.port
            if 'port' not in server_config:
                errors.append("Missing required key: 'server.port'")
            else:
                port = server_config['port']
                if not isinstance(port, int):
                    errors.append(f"'server.port' must be an integer, got {type(port).__name__}")
                elif port < 1 or port > 65535:
                    errors.append(f"'server.port' must be between 1 and 65535, got {port}")

            # Validate server.host
            if 'host' in server_config and not isinstance(server_config['host'], str):
                errors.append(f"'server.host' must be a string, got {type(server_config['host']).__name__}")

            # Validate the local engine selection.
            if server_config.get('backend', DEFAULT_BACKEND) not in SERVER_BACKENDS:
                errors.append(
                    f"'server.backend' must be one of {', '.join(SERVER_BACKENDS)}")
            if 'disable_thinking' in server_config and not isinstance(
                    server_config['disable_thinking'], bool):
                errors.append(
                    "'server.disable_thinking' must be a boolean, got "
                    f"{type(server_config['disable_thinking']).__name__}")
            inf = server_config.get('inferzero', {})
            if not isinstance(inf, dict):
                errors.append("'server.inferzero' must be an object")
            else:
                gpus = inf.get('gpus', 1)
                if isinstance(gpus, bool) or not isinstance(gpus, int) or not (1 <= gpus <= 64):
                    errors.append(f"'server.inferzero.gpus' must be an integer 1-64, got {gpus!r}")
                if inf.get('fit', 'auto') not in FIT_MODES:
                    errors.append(
                        f"'server.inferzero.fit' must be one of {', '.join(FIT_MODES)}")
                if inf.get('npu', '') not in NPU_MODES:
                    errors.append(
                        f"'server.inferzero.npu' must be one of {', '.join(repr(m) for m in NPU_MODES)}")
                for key in ('budget_gb', 'expert_cache_gb', 'prefix_cache_gb'):
                    value = inf.get(key, 0.0)
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                        errors.append(
                            f"'server.inferzero.{key}' must be a non-negative number, got {value!r}")
                for key in ('fast', 'no_prefix_cache'):
                    if key in inf and not isinstance(inf[key], bool):
                        errors.append(
                            f"'server.inferzero.{key}' must be a boolean, got {type(inf[key]).__name__}")
                extra = inf.get('extra_args', [])
                if not isinstance(extra, list) or not all(isinstance(item, str) for item in extra):
                    errors.append("'server.inferzero.extra_args' must be a list of strings")

        if 'paths' in self._config:
            paths = self._config['paths']
            if not isinstance(paths, dict):
                errors.append("'paths' must be an object")
            elif 'inferzero_exe' in paths and not isinstance(paths['inferzero_exe'], str):
                errors.append(
                    f"'paths.inferzero_exe' must be a string, got {type(paths['inferzero_exe']).__name__}")

        # Validate ui section if it exists
        if 'ui' in self._config:
            ui_config = self._config['ui']
            if not isinstance(ui_config, dict):
                errors.append("'ui' must be an object")
                ui_config = None

            # Validate ui.auto_scroll is boolean if present
            if ui_config is not None and 'auto_scroll' in ui_config:
                if not isinstance(ui_config['auto_scroll'], bool):
                    errors.append(f"'ui.auto_scroll' must be a boolean, got {type(ui_config['auto_scroll']).__name__}")
            if ui_config is not None and ui_config.get('context_mode', 'none') not in ('none', 'story'):
                errors.append("'ui.context_mode' must be 'none' or 'story'")
            if ui_config is not None and ui_config.get('theme', 'dark') not in ('dark', 'light'):
                errors.append("'ui.theme' must be 'dark' or 'light'")
            if ui_config is not None and 'reduce_motion' in ui_config:
                if not isinstance(ui_config['reduce_motion'], bool):
                    errors.append(
                        "'ui.reduce_motion' must be a boolean, got "
                        f"{type(ui_config['reduce_motion']).__name__}")
            if ui_config is not None and 'notify_on_complete' in ui_config:
                if not isinstance(ui_config['notify_on_complete'], bool):
                    errors.append(
                        "'ui.notify_on_complete' must be a boolean, got "
                        f"{type(ui_config['notify_on_complete']).__name__}")
            if ui_config is not None and 'font_scale' in ui_config:
                scale = ui_config['font_scale']
                if isinstance(scale, bool) or not isinstance(scale, (int, float)):
                    errors.append(
                        "'ui.font_scale' must be a number, got "
                        f"{type(scale).__name__}")
                elif not (0.8 <= float(scale) <= 1.5):
                    errors.append(f"'ui.font_scale' must be between 0.8 and 1.5, got {scale}")

        if 'asr_server' in self._config:
            asr_srv = self._config['asr_server']
            if not isinstance(asr_srv, dict):
                errors.append("'asr_server' must be an object")
            else:
                if 'port' in asr_srv:
                    port = asr_srv['port']
                    if isinstance(port, bool) or not isinstance(port, int):
                        errors.append(
                            f"'asr_server.port' must be an integer, got {type(port).__name__}")
                    elif port < 1 or port > 65535:
                        errors.append(f"'asr_server.port' must be between 1 and 65535, got {port}")
                if 'host' in asr_srv and not isinstance(asr_srv['host'], str):
                    errors.append(
                        f"'asr_server.host' must be a string, got {type(asr_srv['host']).__name__}")
                if 'mode' in asr_srv and asr_srv['mode'] not in (
                    'local_server', 'external_api', 'whisper_cli'
                ):
                    errors.append(
                        "'asr_server.mode' must be 'local_server', 'external_api' or 'whisper_cli'"
                    )
                asr_backend = asr_srv.get('backend', '')
                if asr_backend not in ('', *SERVER_BACKENDS):
                    errors.append(
                        f"'asr_server.backend' must be '', one of {', '.join(SERVER_BACKENDS)}")
                asr_slots = asr_srv.get('asr_slots', 1)
                if isinstance(asr_slots, bool) or not isinstance(asr_slots, int) or not (1 <= asr_slots <= 4):
                    errors.append(
                        f"'asr_server.asr_slots' must be an integer 1-4, got {asr_slots!r}")
                asr_extra = asr_srv.get('inferzero_extra_args', [])
                if not isinstance(asr_extra, list) or not all(isinstance(item, str) for item in asr_extra):
                    errors.append(
                        "'asr_server.inferzero_extra_args' must be a list of strings")

        # Validate translation section if it exists
        if 'translation' in self._config:
            trans_config = self._config['translation']

            # Validate enabled is boolean if present
            if 'enabled' in trans_config:
                if not isinstance(trans_config['enabled'], bool):
                    errors.append(f"'translation.enabled' must be a boolean, got {type(trans_config['enabled']).__name__}")

        # Validate whisper section if it exists
        if 'whisper' in self._config:
            whisper_config = self._config['whisper']
            if not isinstance(whisper_config, dict):
                errors.append("'whisper' must be an object")
            else:
                if whisper_config.get('backend', 'whisper_cli') not in ASR_BACKENDS:
                    errors.append(
                        f"'whisper.backend' must be one of {', '.join(ASR_BACKENDS)}"
                    )
                if whisper_config.get('output_format', 'srt') not in ('srt', 'txt'):
                    errors.append("'whisper.output_format' must be 'srt' or 'txt'")
                if 'qwen3_asr' in whisper_config:
                    qwen_cfg = whisper_config['qwen3_asr']
                    if not isinstance(qwen_cfg, dict):
                        errors.append("'whisper.qwen3_asr' must be an object")
                    else:
                        if any(k in qwen_cfg for k in ASR_SECRET_FIELDS):
                            errors.append(
                                "whisper.qwen3_asr must not store API keys in config.json"
                            )
                        if qwen_cfg.get('timestamp_mode', 'auto') not in TIMESTAMP_MODES:
                            errors.append(
                                "'whisper.qwen3_asr.timestamp_mode' must be 'auto', 'server' or 'silence'"
                            )
                        if qwen_cfg.get('response_format', 'auto') not in RESPONSE_FORMATS:
                            errors.append(
                                "'whisper.qwen3_asr.response_format' must be 'auto', 'srt', 'verbose_json' or 'json'"
                            )
                        if qwen_cfg.get('upload_format', 'wav') not in UPLOAD_FORMATS:
                            errors.append(
                                "'whisper.qwen3_asr.upload_format' must be 'wav' or 'flac'"
                            )

        # Validate llm section if it exists
        if 'llm' in self._config:
            llm_config = self._config['llm']
            if llm_config.get('mode', 'local') not in ('local', 'remote'):
                errors.append("'llm.mode' must be 'local' or 'remote'")
            if not isinstance(llm_config.get('profiles', []), list):
                errors.append("'llm.profiles' must be a list")
            for profile in llm_config.get('profiles', []) or []:
                if not isinstance(profile, dict):
                    errors.append("'llm.profiles' entries must be objects")
                    break
                if 'api_key' in profile or 'session_api_key' in profile:
                    errors.append("llm profiles must not store API keys in config.json")

        return errors

    def _merge_configs(self, user_config: Dict[str, Any], default_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Deep merge user config with default config.

        User values take precedence. Missing values are filled with defaults.
        Preserves extra keys not in defaults.

        Args:
            user_config: User-provided configuration
            default_config: Default configuration

        Returns:
            Merged configuration dictionary
        """
        result = copy.deepcopy(default_config)

        for key, value in user_config.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                # Recursively merge nested dictionaries
                result[key] = self._merge_configs(value, result[key])
            else:
                # User value overrides default (including new keys)
                result[key] = copy.deepcopy(value)

        return result

    def _save_to_file(self, config: Dict[str, Any]) -> None:
        """
        Internal method to save configuration to file.

        The write is atomic (temp file + replace via utils.atomic_io), so a
        crash mid-write can never truncate an existing config.json. On a
        write or replacement failure the previous file bytes are preserved
        and the exception propagates to the caller.

        In-memory state on save failure: ``set()`` mutates ``self._config``
        before saving, so a failed save leaves the in-memory config holding
        the new value while the file still holds the old one. The next
        successful save re-publishes the in-memory state; the discrepancy
        lasts only until then, and reloading from disk is what discards the
        unsaved values. Unknown keys the file carried are always preserved:
        ``_merge_configs`` keeps extra user keys and this method writes the
        merged dict verbatim.

        Args:
            config: Configuration dictionary to save
        """
        self.config_path.parent.mkdir(parents=True, exist_ok=True)

        payload = json.dumps(config, indent=2, ensure_ascii=False)
        atomic_write_text(self.config_path, payload)
