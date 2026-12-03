def create_whisper_lora(pretrained, dtype, lora, local_files_only=True, revision=None):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(
        pretrained, dtype=getattr(torch, dtype), revision=revision, local_files_only=local_files_only,
    )
    # Generic PEFT forwarding preserves Whisper's input_features argument.
    return get_peft_model(model, LoraConfig(**lora))
