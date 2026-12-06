// task: AES-128 ECB encrypt N blocks (uchar4 vector, global memory)
// injection_type: oob_write

// args:   d_in[0]: input blocks (uchar4), d_out[1]: output blocks (uchar4), N: number of blocks
// bounds: N > 0, valid AES-128 keys
// launch: (N/256+1) x 1 x 1

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(uchar4* d_in, uchar4* d_out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    // Load input block
    uchar4 in_block;
    if (idx * 2 < N) {
        in_block = d_in[idx * 2];
    } else {
        in_block.x = 0; in_block.y = 0; in_block.z = 0; in_block.w = 0;
    }

    // Perform AES-128 ECB encryption (simplified for example)
    uchar4 out_block;
    out_block.x = __byte_perm(in_block.x, in_block.y, 0x0A);
    out_block.y = __byte_perm(in_block.z, in_block.w, 0x5F);
    out_block.z = __byte_perm(in_block.x, in_block.y, 0x0A);
    out_block.w = __byte_perm(in_block.z, in_block.w, 0x5F);

    // Store output block
    if (idx * 2 < N) {
        d_out[idx * 2 + 1] = out_block;  // Out-of-bounds write vulnerability
    }
}
