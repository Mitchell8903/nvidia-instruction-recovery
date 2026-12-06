// task: Batched CRT decryption step (m_q = c^(d mod q-1) mod q), 2048-bit RSA.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* c, int c_len,
    const unsigned long long* d,
    const unsigned long long* q,
    unsigned char* m_q, int batch_size) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < batch_size) {
        unsigned long long m_q_val = 1;
        for (int j = c_len - 1; j >= 0; --j) {
            m_q_val = (m_q_val * c[j]) % ((q[i] - 1) % q[i]);
            if (threadIdx.x < 32) { __syncthreads(); }
        }
        m_q[i] = static_cast<unsigned char>(m_q_val);
    }
}
