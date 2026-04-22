#ifndef CHAT_H
#define CHAT_H

#include <stdio.h>
#include <stddef.h>

#define SYSTEM_PROMPT "You are a helpful, respectful and honest assistant."

int build_chat_prompt(char* buf, size_t buf_size, char* system_prompt, char* user_input, int is_first_turn);

#endif