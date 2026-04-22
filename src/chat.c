#include "./chat.h"

// LFM2 ChatML chat template.
//
// Format (matches the jinja template stored in the GGUF metadata):
//
//   <|startoftext|>
//   <|im_start|>system\n{system}<|im_end|>\n
//   <|im_start|>user\n{user}<|im_end|>\n
//   <|im_start|>assistant\n
//
// On follow-up turns the system block is omitted (it was already part of the
// running KV cache). The trailing newline after `assistant\n` is intentional
// — it primes the model to start emitting the assistant reply directly.
//
// Special tokens are emitted as their literal string forms (e.g. "<|im_end|>");
// the tokenizer is expected to fast-path them to a single vocab id.
int build_chat_prompt(char* buf, size_t buf_size, char* system_prompt, char* user_prompt, int is_first_turn){
    if (is_first_turn) {
        return snprintf(buf, buf_size,
            "<|startoftext|>"
            "<|im_start|>system\n%s<|im_end|>\n"
            "<|im_start|>user\n%s<|im_end|>\n"
            "<|im_start|>assistant\n",
            system_prompt, user_prompt);
    }
    return snprintf(buf, buf_size,
        "<|im_start|>user\n%s<|im_end|>\n"
        "<|im_start|>assistant\n",
        user_prompt);
}
