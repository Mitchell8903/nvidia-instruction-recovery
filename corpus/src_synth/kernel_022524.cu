// task: Update ant's tabu list with current node (int).
// injection_type: oob_read

// args:   int *tabuList, int currentNode, int tabuSize
// bounds: tabuList is at least tabuSize elements long
// launch: grid-stride loop; 1 block, tabuSize threads

extern "C" __global__ void kernel_entry(int *tabuList, int currentNode, int tabuSize) {
    const int tid = threadIdx.x;
    
    if (tid <= tabuSize) { // <-- Change from < to <=
        tabuList[tid] = currentNode;
    }
}
