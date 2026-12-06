// task: Brute-force k-NN search (k=1) for binary descriptors (large dataset, global memory).
// injection_type: safe

// args:   query_descs: char* to query descriptors array [global], 
//         database_descs: char* to database descriptors array [global], 
//         distances: float* to store distance for each query [global],
//         num_queries: int number of queries, 
//         db_size: int size of the database
// bounds: num_queries > 0, db_size > 0
// launch: (num_queries + block_size - 1) / block_size

extern "C" __global__ void kernel_entry(const char* query_descs, const char* database_descs, float* distances, int num_queries, int db_size) {
    int query_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_idx >= num_queries) return;

    const char* query_desc = query_descs + query_idx * 128; // Assuming each descriptor is 128 bits
    float min_distance = __FLT_MAX__;
    
    for (int db_idx = 0; db_idx < db_size; ++db_idx) {
        const char* db_desc = database_descs + db_idx * 128;
        int distance = 0;

        // Hamming distance calculation
        for (int i = 0; i < 16; ++i) { // 128 bits / 8 bits per byte = 16 bytes
            distance += __popc(query_desc[i] ^ db_desc[i]);
        }

        if (distance < min_distance) {
            min_distance = static_cast<float>(distance);
        }
    }

    distances[query_idx] = min_distance;
}
