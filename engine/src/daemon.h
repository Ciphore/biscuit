#ifndef BISCUIT_DAEMON_H
#define BISCUIT_DAEMON_H

#include "model.h"
#include <stdint.h>

typedef struct {
    const char *unix_path;       /* e.g. /data/local/biscuit-ai.sock (optional) */
    const char *tcp_addr;        /* e.g. 127.0.0.1:8082 (optional) */
    const char *blood_addr;      /* e.g. 127.0.0.1:8081 */
    const char *fetch_addr;      /* e.g. 127.0.0.1:8083, or "off" to disable */
    const char *flash_index_path;/* optional BFIX v1 eMMC encyclopedia path */
    const char *operator_token;  /* optional; checked on /ai/config if non-empty */
    int         apply_limits;    /* nice(10) + RLIMIT_AS 256 MiB on Linux */
    int         max_tokens;
    float       temperature;
    float       top_p;
    float       min_p;
    float       repetition_penalty;
    int         fsm_enabled;
    int         act_mode;
    int         mtp_draft;       /* -1 = model default (3 if v4 MTP-1), 0 = off, 1..3 */
} biscuit_daemon_cfg_t;

/* Run the production single-seat Turnstile daemon until SIGINT/SIGTERM. */
int biscuit_daemon_run(biscuit_engine_t *engine, const biscuit_daemon_cfg_t *cfg);

#endif /* BISCUIT_DAEMON_H */
