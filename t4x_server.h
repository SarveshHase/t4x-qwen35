/*
 * t4x_server.h - Zero-dependency embedded POSIX HTTP/1.1 + SSE + OpenAI-compatible
 *                local web server for t4x_qwen35.
 *
 * Endpoints:
 *   GET  /                     -> Embedded offline mobile PWA chat UI
 *   GET  /manifest.json        -> PWA Web App Manifest ("Add to Home screen")
 *   GET  /icon.svg             -> Vector app icon
 *   GET  /api/status           -> Live engine status (kernel, threads, RSS, ctx pos)
 *   POST /api/reset            -> Reset Gated DeltaNet + conv + KV cache state
 *   POST /api/chat             -> Native SSE token stream for the mobile web UI
 *   GET  /v1/models            -> OpenAI-compatible model list
 *   POST /v1/chat/completions  -> OpenAI-compatible chat completions (stream & non-stream)
 */

#ifndef T4X_SERVER_H
#define T4X_SERVER_H

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "t4x_web_ui.h"

static const char T4X_MANIFEST_JSON[] =
    "{\"name\":\"T4x Qwen3.5 Local\",\"short_name\":\"Qwen3.5\","
    "\"start_url\":\"/\",\"display\":\"standalone\","
    "\"background_color\":\"#0C0D0F\",\"theme_color\":\"#0C0D0F\","
    "\"icons\":[{\"src\":\"/icon.svg\",\"sizes\":\"any\",\"type\":\"image/svg+xml\"}]}";

static const char T4X_ICON_SVG[] =
    "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 128 128\">"
    "<rect width=\"128\" height=\"128\" rx=\"28\" fill=\"#0C0D0F\"/>"
    "<rect x=\"34\" y=\"34\" width=\"60\" height=\"60\" rx=\"12\" fill=\"none\" stroke=\"#E56B2D\" stroke-width=\"7\"/>"
    "<path d=\"M48 14v16M80 14v16M48 98v16M80 98v16M14 48h16M14 80h16M98 48h16M98 80h16\" "
    "stroke=\"#E56B2D\" stroke-width=\"7\" stroke-linecap=\"round\"/>"
    "<circle cx=\"64\" cy=\"64\" r=\"10\" fill=\"#F2F1EC\"/>"
    "</svg>";

/* Reliable send-all that returns -1 on client disconnect without SIGPIPE */
static int t4x_send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
#ifdef MSG_NOSIGNAL
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
#else
        ssize_t n = send(fd, p + sent, len - sent, 0);
#endif
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

static void t4x_send_response(int fd, int code, const char *status,
                              const char *ctype, const void *body, size_t body_len) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n",
        code, status, ctype, body_len);
    if (hlen > 0) t4x_send_all(fd, hdr, (size_t)hlen);
    if (body && body_len > 0) t4x_send_all(fd, body, body_len);
}

static int t4x_send_sse_headers(int fd) {
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache, no-transform\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "X-Accel-Buffering: no\r\n"
        "Connection: close\r\n\r\n";
    return t4x_send_all(fd, hdr, strlen(hdr));
}

/* JSON string escaping into dst; returns bytes written (excluding NUL) */
static size_t t4x_json_escape(const char *src, size_t src_len, char *dst, size_t dst_cap) {
    size_t o = 0;
    for (size_t i = 0; i < src_len && o + 8 < dst_cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"')       { dst[o++] = '\\'; dst[o++] = '"'; }
        else if (c == '\\') { dst[o++] = '\\'; dst[o++] = '\\'; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20)  { o += (size_t)snprintf(dst + o, dst_cap - o, "\\u%04x", c); }
        else                { dst[o++] = (char)c; }
    }
    dst[o] = '\0';
    return o;
}

/* Check how many leading bytes of buf[0..len) form complete UTF-8 code points */
static size_t t4x_utf8_complete_len(const uint8_t *buf, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t c = buf[i];
        size_t need = 1;
        if ((c & 0x80) == 0x00)      need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { i++; continue; } /* stray continuation byte: emit safely */
        if (i + need > len) break;
        i += need;
    }
    return i;
}

/* Minimal JSON helpers for flat & OpenAI chat request parsing */
static const char *t4x_json_find_key(const char *json, const char *key) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        p += strlen(pat);
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p == ':') {
            p++;
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
            return p;
        }
    }
    return NULL;
}

static int t4x_json_parse_string_at(const char *p, char *out, size_t out_cap, const char **end_out) {
    if (!p || *p != '"') return -1;
    p++;
    size_t o = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            char c = *p++;
            if      (c == 'n')  { if (o + 1 < out_cap) out[o++] = '\n'; }
            else if (c == 'r')  { if (o + 1 < out_cap) out[o++] = '\r'; }
            else if (c == 't')  { if (o + 1 < out_cap) out[o++] = '\t'; }
            else if (c == '"' || c == '\\' || c == '/') { if (o + 1 < out_cap) out[o++] = c; }
            else if (c == 'u' && p[0] && p[1] && p[2] && p[3]) {
                char hex[5] = { p[0], p[1], p[2], p[3], 0 };
                unsigned cp = (unsigned)strtoul(hex, NULL, 16);
                p += 4;
                if (cp < 0x80 && o + 1 < out_cap) out[o++] = (char)cp;
                else if (cp < 0x800 && o + 2 < out_cap) {
                    out[o++] = (char)(0xC0 | (cp >> 6));
                    out[o++] = (char)(0x80 | (cp & 0x3F));
                } else if (o + 3 < out_cap) {
                    out[o++] = (char)(0xE0 | (cp >> 12));
                    out[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    out[o++] = (char)(0x80 | (cp & 0x3F));
                }
            }
        } else {
            if (o + 1 < out_cap) out[o++] = *p;
            p++;
        }
    }
    out[o] = '\0';
    if (*p == '"') p++;
    if (end_out) *end_out = p;
    return (int)o;
}

static int t4x_json_get_string(const char *json, const char *key, char *out, size_t cap) {
    const char *v = t4x_json_find_key(json, key);
    return t4x_json_parse_string_at(v, out, cap, NULL);
}

static float t4x_json_get_float(const char *json, const char *key, float defv) {
    const char *v = t4x_json_find_key(json, key);
    if (!v) return defv;
    return (float)atof(v);
}

static int t4x_json_get_int(const char *json, const char *key, int defv) {
    const char *v = t4x_json_find_key(json, key);
    if (!v) return defv;
    return atoi(v);
}

static int t4x_json_get_bool(const char *json, const char *key, int defv) {
    const char *v = t4x_json_find_key(json, key);
    if (!v) return defv;
    if (strncmp(v, "true", 4) == 0) return 1;
    if (strncmp(v, "false", 5) == 0) return 0;
    return defv;
}

/* Build Qwen chat prompt from OpenAI messages:[{role,content},...] array */
static int t4x_format_openai_messages(const char *body, char *out, size_t cap) {
    const char *arr = t4x_json_find_key(body, "messages");
    if (!arr || *arr != '[') return -1;
    size_t o = 0;
    const char *p = arr;
    char role[64], content[16384];

    while ((p = strchr(p, '{')) != NULL) {
        const char *end = strchr(p, '}');
        if (!end) break;
        /* Safely scan role and content within this object */
        const char *rptr = t4x_json_find_key(p, "role");
        const char *cptr = t4x_json_find_key(p, "content");
        if (rptr && cptr && rptr < end && cptr < end) {
            role[0] = '\0'; content[0] = '\0';
            t4x_json_parse_string_at(rptr, role, sizeof(role), NULL);
            const char *cend = NULL;
            t4x_json_parse_string_at(cptr, content, sizeof(content), &cend);
            int n = snprintf(out + o, cap - o, "<|im_start|>%s\n%s<|im_end|>\n", role, content);
            if (n > 0 && o + (size_t)n < cap) o += (size_t)n;
            if (cend && cend > end) end = cend;
        }
        p = end + 1;
    }
    int tail = snprintf(out + o, cap - o, "<|im_start|>assistant\n");
    if (tail > 0 && o + (size_t)tail < cap) o += (size_t)tail;
    return (int)o;
}

/* Read an entire HTTP request (headers + Content-Length body) */
static char *t4x_read_http_request(int fd, char **body_out, size_t *body_len_out) {
    size_t cap = 65536, used = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;

    char *hdr_end = NULL;
    size_t content_len = 0;

    while (1) {
        if (used + 4096 >= cap) {
            if (cap >= 4 * 1024 * 1024) break;
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
        ssize_t n = recv(fd, buf + used, cap - used - 1, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        used += (size_t)n;
        buf[used] = '\0';

        if (!hdr_end) {
            hdr_end = strstr(buf, "\r\n\r\n");
            if (hdr_end) {
                /* Case-insensitive Content-Length lookup */
                for (char *s = buf; s < hdr_end; s++) {
                    if (strncasecmp(s, "Content-Length:", 15) == 0) {
                        content_len = (size_t)strtoull(s + 15, NULL, 10);
                        break;
                    }
                }
            }
        }
        if (hdr_end) {
            size_t body_have = used - (size_t)((hdr_end + 4) - buf);
            if (body_have >= content_len) break;
        }
    }

    if (!hdr_end) { free(buf); return NULL; }
    *body_out = hdr_end + 4;
    *body_len_out = used - (size_t)((hdr_end + 4) - buf);
    return buf;
}

/* Main blocking HTTP/SSE server loop (single-user local phone engine) */
static int t4x_run_server(t4x_model_t *model, t4x_state_t *state, t4x_pool_t *pool,
                          t4x_tokenizer_t *tok, const char *bind_host, int port) {
    signal(SIGPIPE, SIG_IGN);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); return 1; }

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, bind_host, &addr.sin_addr) <= 0) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        close(srv);
        return 1;
    }
    if (listen(srv, 16) != 0) {
        perror("listen");
        close(srv);
        return 1;
    }

    const char *kernel_name =
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        "ARMv8.2 SDOT";
#else
        "Portable C";
#endif

    fprintf(stderr,
        "\n[t4x-web] Local Chat UI ready -> http://%s:%d/\n"
        "[t4x-web] OpenAI API endpoint  -> http://%s:%d/v1/chat/completions\n"
        "[t4x-web] Tip: Open in Chrome on your phone -> Menu -> Add to Home screen!\n\n",
        bind_host, port, bind_host, port);

    int32_t *prompt_ids = (int32_t *)malloc((size_t)state->max_seq * sizeof(int32_t));
    char *fmt_buf = (char *)malloc(65536);
    char *msg_buf = (char *)malloc(32768);
    int pos = 0;
    int turn = 0;

    while (1) {
        int cfd = accept(srv, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        char *body = NULL;
        size_t body_len = 0;
        char *req = t4x_read_http_request(cfd, &body, &body_len);
        if (!req) { close(cfd); continue; }

        char method[16] = {0}, path[256] = {0};
        sscanf(req, "%15s %255s", method, path);

        if (strcmp(method, "OPTIONS") == 0) {
            t4x_send_response(cfd, 204, "No Content", "text/plain", "", 0);
        } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0)) {
            t4x_send_response(cfd, 200, "OK", "text/html; charset=utf-8",
                              T4X_WEB_UI_HTML, T4X_WEB_UI_HTML_LEN);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/manifest.json") == 0) {
            t4x_send_response(cfd, 200, "OK", "application/manifest+json",
                              T4X_MANIFEST_JSON, strlen(T4X_MANIFEST_JSON));
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/icon.svg") == 0) {
            t4x_send_response(cfd, 200, "OK", "image/svg+xml",
                              T4X_ICON_SVG, strlen(T4X_ICON_SVG));
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/status") == 0) {
            char j[512];
            int n = snprintf(j, sizeof(j),
                "{\"model\":\"Qwen3.5-2B-Q4\",\"layers\":%d,\"vocab\":%d,"
                "\"threads\":%d,\"kernel\":\"%s\",\"ufs_direct\":%s,"
                "\"rss_mb\":%ld,\"pos\":%d,\"max_seq\":%d}",
                model->num_layers, model->vocab_size, pool->nthreads, kernel_name,
                (model->use_ufs_embed && model->ufs_embed.is_direct) ? "true" : "false",
                get_rss_mb(), pos, state->max_seq);
            t4x_send_response(cfd, 200, "OK", "application/json", j, (size_t)n);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
            const char *mjson =
                "{\"object\":\"list\",\"data\":[{\"id\":\"qwen3.5-2b\",\"object\":\"model\",\"owned_by\":\"local-t4x\"}]}";
            t4x_send_response(cfd, 200, "OK", "application/json", mjson, strlen(mjson));
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/reset") == 0) {
            t4x_state_reset(state);
            pos = 0; turn = 0;
            const char *ok = "{\"ok\":true}";
            t4x_send_response(cfd, 200, "OK", "application/json", ok, strlen(ok));
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/chat") == 0) {
            msg_buf[0] = '\0';
            t4x_json_get_string(body, "message", msg_buf, 32768);
            float temp = t4x_json_get_float(body, "temp", 0.6f);
            float top_p = t4x_json_get_float(body, "top_p", 0.9f);
            int max_new = t4x_json_get_int(body, "max_tokens", 512);
            int do_reset = t4x_json_get_bool(body, "reset", 0);
            if (max_new < 1) max_new = 1;
            if (max_new > 2048) max_new = 2048;

            if (do_reset || pos > state->max_seq - 128) {
                t4x_state_reset(state);
                pos = 0; turn = 0;
            }

            if (turn == 0) {
                snprintf(fmt_buf, 65536,
                    "<|im_start|>system\nYou are a helpful, concise assistant.<|im_end|>\n"
                    "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", msg_buf);
            } else {
                snprintf(fmt_buf, 65536,
                    "\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", msg_buf);
            }

            if (t4x_send_sse_headers(cfd) == 0) {
                int n_in = t4x_tok_encode(tok, fmt_buf, prompt_ids, state->max_seq - pos - 1);
                double t_pre0 = t4x_now_sec();
                int pre_done = 0;
                while (pre_done < n_in && pos < state->max_seq - 1) {
                    int chunk = n_in - pre_done;
                    if (chunk > T4X_PREFILL_CHUNK) chunk = T4X_PREFILL_CHUNK;
                    if (pos + chunk >= state->max_seq) chunk = state->max_seq - 1 - pos;
                    int is_last = (pre_done + chunk >= n_in);
                    t4x_forward_batch(model, state, pool, prompt_ids + pre_done, chunk, pos, is_last);
                    pos += chunk;
                    pre_done += chunk;
                }
                double t_pre = t4x_now_sec() - t_pre0;
                double pre_tps = (t_pre > 0.0) ? ((double)pre_done / t_pre) : 0.0;

                char ev[1024];
                int evn = snprintf(ev, sizeof(ev),
                    "data: {\"type\":\"prefill\",\"tokens\":%d,\"tok_s\":%.2f}\n\n",
                    pre_done, pre_tps);
                int alive = (t4x_send_all(cfd, ev, (size_t)evn) == 0);

                double t_dec0 = t4x_now_sec();
                int n_gen = 0;
                uint8_t u8buf[64];
                size_t u8len = 0;
                int32_t tid = t4x_sample(state->logits, model->vocab_size, temp, top_p);

                while (alive && n_gen < max_new && pos < state->max_seq - 1) {
                    if (tid == Q35_EOS_TOKEN || tid == Q35_IM_END_TOKEN) break;
                    size_t plen = 0;
                    const char *piece = t4x_tok_decode_piece(tok, tid, &plen);
                    if (plen > 0) {
                        if (u8len + plen < sizeof(u8buf)) {
                            memcpy(u8buf + u8len, piece, plen);
                            u8len += plen;
                        }
                        size_t ready = t4x_utf8_complete_len(u8buf, u8len);
                        if (ready > 0) {
                            char esc[512];
                            t4x_json_escape((const char *)u8buf, ready, esc, sizeof(esc));
                            evn = snprintf(ev, sizeof(ev), "data: {\"type\":\"token\",\"text\":\"%s\"}\n\n", esc);
                            if (t4x_send_all(cfd, ev, (size_t)evn) != 0) { alive = 0; break; }
                            memmove(u8buf, u8buf + ready, u8len - ready);
                            u8len -= ready;
                        }
                    }
                    n_gen++;
                    if (n_gen >= max_new) break;
                    t4x_forward_token(model, state, pool, tid, pos++, 1);
                    tid = t4x_sample(state->logits, model->vocab_size, temp, top_p);
                }

                /* Append <|im_end|> into state so next turn continues cleanly */
                if (pos < state->max_seq - 1) {
                    t4x_forward_token(model, state, pool, Q35_IM_END_TOKEN, pos++, 0);
                }

                double t_dec = t4x_now_sec() - t_dec0;
                double dec_tps = (t_dec > 0.0) ? ((double)n_gen / t_dec) : 0.0;
                if (alive) {
                    evn = snprintf(ev, sizeof(ev),
                        "data: {\"type\":\"done\",\"prefill_tok\":%d,\"prefill_tok_s\":%.2f,"
                        "\"decode_tok\":%d,\"decode_tok_s\":%.2f,\"rss_mb\":%ld,\"pos\":%d,\"max_seq\":%d}\n\n"
                        "data: [DONE]\n\n",
                        pre_done, pre_tps, n_gen, dec_tps, get_rss_mb(), pos, state->max_seq);
                    t4x_send_all(cfd, ev, (size_t)evn);
                }
                turn++;
                fprintf(stderr, "[t4x-web] turn %d | prefill %d @ %.1f tok/s | decode %d @ %.1f tok/s | RSS %ld MB\n",
                        turn, pre_done, pre_tps, n_gen, dec_tps, get_rss_mb());
            }
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
            /* OpenAI-compatible endpoint (stateless full history replay) */
            float temp = t4x_json_get_float(body, "temperature", 0.6f);
            float top_p = t4x_json_get_float(body, "top_p", 0.9f);
            int max_new = t4x_json_get_int(body, "max_tokens", 512);
            int stream = t4x_json_get_bool(body, "stream", 0);
            if (max_new < 1) max_new = 1;
            if (max_new > 2048) max_new = 2048;

            t4x_state_reset(state);
            pos = 0; turn = 0;

            if (t4x_format_openai_messages(body, fmt_buf, 65536) <= 0) {
                const char *err = "{\"error\":{\"message\":\"Missing messages array\"}}";
                t4x_send_response(cfd, 400, "Bad Request", "application/json", err, strlen(err));
            } else {
                int n_in = t4x_tok_encode(tok, fmt_buf, prompt_ids, state->max_seq - 1);
                int pre_done = 0;
                while (pre_done < n_in && pos < state->max_seq - 1) {
                    int chunk = n_in - pre_done;
                    if (chunk > T4X_PREFILL_CHUNK) chunk = T4X_PREFILL_CHUNK;
                    int is_last = (pre_done + chunk >= n_in);
                    t4x_forward_batch(model, state, pool, prompt_ids + pre_done, chunk, pos, is_last);
                    pos += chunk;
                    pre_done += chunk;
                }

                if (stream) {
                    int alive = (t4x_send_sse_headers(cfd) == 0);
                    int n_gen = 0;
                    uint8_t u8buf[64];
                    size_t u8len = 0;
                    int32_t tid = t4x_sample(state->logits, model->vocab_size, temp, top_p);
                    char ev[1024];

                    while (alive && n_gen < max_new && pos < state->max_seq - 1) {
                        if (tid == Q35_EOS_TOKEN || tid == Q35_IM_END_TOKEN) break;
                        size_t plen = 0;
                        const char *piece = t4x_tok_decode_piece(tok, tid, &plen);
                        if (plen > 0 && u8len + plen < sizeof(u8buf)) {
                            memcpy(u8buf + u8len, piece, plen);
                            u8len += plen;
                        }
                        size_t ready = t4x_utf8_complete_len(u8buf, u8len);
                        if (ready > 0) {
                            char esc[512];
                            t4x_json_escape((const char *)u8buf, ready, esc, sizeof(esc));
                            int evn = snprintf(ev, sizeof(ev),
                                "data: {\"id\":\"t4x-1\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen3.5-2b\","
                                "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n", esc);
                            if (t4x_send_all(cfd, ev, (size_t)evn) != 0) { alive = 0; break; }
                            memmove(u8buf, u8buf + ready, u8len - ready);
                            u8len -= ready;
                        }
                        n_gen++;
                        if (n_gen >= max_new) break;
                        t4x_forward_token(model, state, pool, tid, pos++, 1);
                        tid = t4x_sample(state->logits, model->vocab_size, temp, top_p);
                    }
                    if (alive) {
                        const char *fin =
                            "data: {\"id\":\"t4x-1\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen3.5-2b\","
                            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
                            "data: [DONE]\n\n";
                        t4x_send_all(cfd, fin, strlen(fin));
                    }
                } else {
                    size_t cap_out = 65536, len_out = 0;
                    char *raw_out = (char *)malloc(cap_out);
                    int n_gen = 0;
                    int32_t tid = t4x_sample(state->logits, model->vocab_size, temp, top_p);
                    while (n_gen < max_new && pos < state->max_seq - 1) {
                        if (tid == Q35_EOS_TOKEN || tid == Q35_IM_END_TOKEN) break;
                        size_t plen = 0;
                        const char *piece = t4x_tok_decode_piece(tok, tid, &plen);
                        if (plen > 0 && len_out + plen + 1 < cap_out) {
                            memcpy(raw_out + len_out, piece, plen);
                            len_out += plen;
                        }
                        n_gen++;
                        if (n_gen >= max_new) break;
                        t4x_forward_token(model, state, pool, tid, pos++, 1);
                        tid = t4x_sample(state->logits, model->vocab_size, temp, top_p);
                    }
                    raw_out[len_out] = '\0';
                    char *esc = (char *)malloc(len_out * 2 + 64);
                    t4x_json_escape(raw_out, len_out, esc, len_out * 2 + 64);
                    char *resp = (char *)malloc(len_out * 2 + 512);
                    int rn = snprintf(resp, len_out * 2 + 512,
                        "{\"id\":\"t4x-1\",\"object\":\"chat.completion\",\"model\":\"qwen3.5-2b\","
                        "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
                        "\"finish_reason\":\"stop\"}],"
                        "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                        esc, pre_done, n_gen, pre_done + n_gen);
                    t4x_send_response(cfd, 200, "OK", "application/json", resp, (size_t)rn);
                    free(raw_out); free(esc); free(resp);
                }
            }
        } else {
            const char *nf = "{\"error\":\"Not found\"}";
            t4x_send_response(cfd, 404, "Not Found", "application/json", nf, strlen(nf));
        }

        free(req);
        close(cfd);
    }

    free(prompt_ids);
    free(fmt_buf);
    free(msg_buf);
    close(srv);
    return 0;
}

#endif /* T4X_SERVER_H */
