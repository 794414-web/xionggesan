#ifndef Q8B_QNN_RUNNER_H
#define Q8B_QNN_RUNNER_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Native QNN dataType codes: UINT8=0x0108, FLOAT16=0x0216, FLOAT32=0x0232. */
typedef struct {
  const char *name;
  uint32_t dtype;
  uint32_t rank;
  uint32_t dims[8];
} Q8bQnnSpec;
typedef struct {
  Q8bQnnSpec spec;
  void *data;
  uint64_t bytes;
} Q8bQnnBuffer;
/* At most one initialization attempt per process. No retry/reset API exists. */
void *q8b_qnn_runtime_create(const char *library_dir, char *error, uint32_t error_size);
void *q8b_qnn_graph_load(void *runtime, const char *context_file, const char *graph_name,
                         const Q8bQnnSpec *inputs, uint32_t num_inputs,
                         const Q8bQnnSpec *outputs, uint32_t num_outputs,
                         char *error, uint32_t error_size);
int q8b_qnn_execute(void *graph, const Q8bQnnBuffer *inputs, uint32_t num_inputs,
                     Q8bQnnBuffer *outputs, uint32_t num_outputs, uint64_t *qnn_time_ns,
                     char *error, uint32_t error_size);
int q8b_qnn_graph_free(void *graph, char *error, uint32_t error_size);
int q8b_qnn_runtime_free(void *runtime, char *error, uint32_t error_size);
uint32_t q8b_qnn_abi_version(void);
#ifdef __cplusplus
}
#endif
#endif
