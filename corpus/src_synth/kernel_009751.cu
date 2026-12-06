// task: Search a protein database using a sequence tag approach (char, exact string match)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   db:       pointer to the protein database in shared memory
//         db_size:  size of the protein database
//         query:    pointer to the sequence tag in global memory
//         query_len:size of the sequence tag
// bounds: db and db + db_size are valid pointers, query and query + query_len are valid pointers
// launch: grid-stride loop over the database entries

extern "C" __global__ void kernel_entry(const char* db, int db_size, const char* query, int query_len) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= db_size) return;

    const char* current_seq = db + tid * 1024; // Assuming each entry is at most 1024 characters
    for (int i = 0; i <= db_size - query_len; ++i) {
        int match = 1;
        for (int j = 0; j < query_len && match; ++j) {
            if (current_seq[i + j] != query[j]) {
                match = 0;
            }
        }
        if (match) {
            // Found a match, perform further operations here
            // For example, mark the entry or return its index
            break;
        }
    }

    __syncthreads(); // Divergent barrier: only some threads will reach this point
}
