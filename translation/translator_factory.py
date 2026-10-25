"""Select the owner of the translation workflow from the run snapshot."""


def create_translator(config, *, local_factory=None):
    target = config.get('target')
    if target is not None and target.mode == 'opencode':
        from translation.opencode_session import OpenCodeFileTranslator
        return OpenCodeFileTranslator(config)
    if local_factory is None:
        from translation.local_llm_translator import LocalLLMTranslator
        local_factory = LocalLLMTranslator
    return local_factory(config)
