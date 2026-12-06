CONTEXT_MODE_LABELS = {
    'none': '標準翻譯',
    'story': '全文理解翻譯',
}


def context_mode_from_label(value):
    if value in CONTEXT_MODE_LABELS:
        return value
    for mode, label in CONTEXT_MODE_LABELS.items():
        if value == label:
            return mode
    return 'none'


def set_config_values(config_manager, values):
    """Set several dotted keys, using one atomic write when available.

    Test doubles and older ConfigManager implementations may only expose
    ``set``; falling back keeps the call sites usable without duplicating the
    batching decision in every UI surface.
    """
    set_many = getattr(config_manager, 'set_many', None)
    if callable(set_many):
        set_many(values)
        return
    for key, value in values.items():
        config_manager.set(key, value)


def build_translation_config(config_manager, target):
    """Translate-run settings, with the LLM endpoint supplied by `target`.

    Consumers no longer decide where the LLM lives: llm_target.resolve_llm_target
    produced the target (local llama-server or a remote profile), and this
    builder spreads it into the config dict the translator reads. Everything
    else is UI-level translation tuning, identical for both backends.
    """
    def setting(key, default):
        return config_manager.get(key, default) if config_manager is not None else default

    return {
        # Backend selection, concentrated here and in llm_target.
        'api_url': target.api_url,
        'model': target.model,
        'api_key': target.api_key,
        'proxy': target.proxy,
        'target': target,
        'max_tokens': setting('ui.max_tokens', 16384),
        'temperature': setting('ui.temperature', 0.2),
        'batch_size': setting('ui.batch_size', 15),
        'max_workers': target.max_workers,
        'single_step': setting('ui.single_step', True),
        # Only a local llama-server/serverz understands chat_template_kwargs;
        # a remote provider may reject the field.
        'disable_thinking': bool(setting('server.disable_thinking', False))
                            and getattr(target, 'mode', 'local') == 'local',
        'context_mode': context_mode_from_label(
            setting('ui.context_mode', 'none')
        ),
        # Filled from Translation Preflight for each run.  max_tokens is an
        # output cap and must never stand in for the server's input capacity.
        'context_size': None,
    }
