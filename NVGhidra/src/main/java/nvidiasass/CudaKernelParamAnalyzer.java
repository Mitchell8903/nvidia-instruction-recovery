/* Device-side kernel parameter recovery.
 *
 * For each kernel in a loaded cubin, reads its parameter layout from .nv.info and
 * annotates the listing (see CudaParamAnnotator). Needs no host program; when one is
 * present, CudaHostAnalyzer re-applies it with the declared types.
 */
package nvidiasass;

import ghidra.app.services.AbstractAnalyzer;
import ghidra.app.services.AnalysisPriority;
import ghidra.app.services.AnalyzerType;
import ghidra.app.util.importer.MessageLog;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressSetView;
import ghidra.program.model.listing.Program;
import ghidra.program.model.mem.MemoryBlock;
import ghidra.util.exception.CancelledException;
import ghidra.util.task.TaskMonitor;

public class CudaKernelParamAnalyzer extends AbstractAnalyzer {

    public static final String NAME = "CUDA Kernel Parameters";
    private static final String DESCRIPTION =
        "Recovers each kernel's constant-bank parameter layout from the cubin's "
        + ".nv.info sections and cross-references the instructions that read it.";

    public CudaKernelParamAnalyzer() {
        super(NAME, DESCRIPTION, AnalyzerType.BYTE_ANALYZER);
        // After disassembly: the parameter reads have to be instructions before
        // they can be commented and cross-referenced.
        setPriority(AnalysisPriority.LOW_PRIORITY);
        setDefaultEnablement(true);
        setSupportsOneTimeAnalysis();
    }

    /** Only our own SASS programs carry .nv.info sections. */
    @Override
    public boolean canAnalyze(Program program) {
        return program != null
            && SassLanguages.smOf(program.getLanguageID().getIdAsString()) >= 0;
    }

    @Override
    public boolean added(Program program, AddressSetView set, TaskMonitor monitor, MessageLog log)
            throws CancelledException {
        int kernels = 0;
        int slots = 0;
        int uses = 0;
        for (MemoryBlock block : program.getMemory().getBlocks()) {
            monitor.checkCancelled();
            String kernel = CudaKernelParams.kernelOfInfoBlock(block.getName());
            if (kernel == null) continue;

            CudaKernelParams params = CudaKernelParams.forKernel(program, kernel);
            if (params == null) continue;          // takes no parameters, or unreadable

            CudaParamAnnotator.Result r = CudaParamAnnotator.apply(
                program, kernel, kernelEntry(program, kernel), params, null);
            if (r == null) continue;
            kernels++;
            slots += r.labelled;
            uses += r.referenced;
        }
        if (kernels == 0) {
            return false;
        }
        log.appendMsg(NAME, "Recovered parameters for " + kernels + " kernel(s): "
            + slots + " slot(s) labelled, " + uses + " parameter read(s) cross-referenced.");
        return true;
    }

    /**
     * A kernel's entry address: the start of its text block, which the loader has
     * already turned into a function. Null if the cubin has no code for it.
     */
    static Address kernelEntry(Program program, String kernel) {
        MemoryBlock text = program.getMemory().getBlock(".text." + kernel);
        return text == null ? null : text.getStart();
    }
}
