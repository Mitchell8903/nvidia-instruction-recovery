// Print the kernel parameter mapping CudaKernelParamAnalyzer / CudaParamAnnotator
// placed in the current device program: the parameter table above each kernel
// entry, the labelled constant-bank slots, and every instruction cross-referenced
// to one. Used by tools/param_test.sh; also a quick way to see a cubin's kernel
// signatures without a host binary.
import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressSet;
import ghidra.program.model.listing.CommentType;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.mem.MemoryBlock;
import ghidra.program.model.symbol.Reference;
import ghidra.program.model.symbol.Symbol;

public class ReportCudaParams extends GhidraScript {
	public void run() throws Exception {
		int kernels = 0, slots = 0, refs = 0;
		for (MemoryBlock b : currentProgram.getMemory().getBlocks()) {
			if (!b.getName().startsWith(".text.")) {
				continue;
			}
			String kernel = b.getName().substring(".text.".length());
			String table = currentProgram.getListing()
				.getComment(CommentType.PRE, b.getStart());
			if (table == null) {
				continue;
			}
			kernels++;
			println("PARAMTABLE " + kernel + " | " + table.replace('\n', '|'));

			for (Symbol s : currentProgram.getSymbolTable().getAllSymbols(false)) {
				if (!s.getName().startsWith(kernel + "_param_")) {
					continue;
				}
				String note = currentProgram.getListing()
					.getComment(CommentType.EOL, s.getAddress());
				println("PARAMSLOT  " + kernel + " " + s.getName() + " @ " + s.getAddress()
					+ "  " + (note == null ? "" : note));
				slots++;
			}
			for (Instruction i : currentProgram.getListing()
					.getInstructions(new AddressSet(b.getStart(), b.getEnd()), true)) {
				String c = currentProgram.getListing()
					.getComment(CommentType.EOL, i.getAddress());
				if (c == null) {
					continue;
				}
				StringBuilder to = new StringBuilder();
				for (Reference r : i.getReferencesFrom()) {
					Symbol s = currentProgram.getSymbolTable()
						.getPrimarySymbol(r.getToAddress());
					if (s != null && s.getName().contains("_param_")) {
						to.append(' ').append(s.getName());
					}
				}
				println("PARAMUSE   " + kernel + " " + i.getAddress() + "  [" + i + "]  "
					+ c + "  ->" + (to.length() == 0 ? " <no ref>" : to));
				refs++;
			}
		}
		println("PARAMSUMMARY program=" + currentProgram.getName()
			+ " kernels=" + kernels + " slots=" + slots + " uses=" + refs);
	}
}
