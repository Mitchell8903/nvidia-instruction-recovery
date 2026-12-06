// Print the host<->device kernel cross-references CudaHostAnalyzer placed in the
// current program: every "CUDA" bookmark, and the external references starting at a
// bookmarked address (ordinary imports are not counted). Also says when the analyzer
// does not apply to this program, so an empty report is not mistaken for no links.
import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Bookmark;
import ghidra.program.model.listing.BookmarkType;
import ghidra.program.model.listing.CommentType;
import ghidra.program.model.symbol.ExternalLocation;
import ghidra.program.model.symbol.ExternalReference;
import ghidra.program.model.symbol.Reference;
import ghidra.program.model.symbol.Symbol;
import java.util.HashSet;
import java.util.Iterator;
import java.util.Set;
import nvidiasass.CudaKernelLink;
import nvidiasass.SassLanguages;

public class ReportCudaLinks extends GhidraScript {

	/** Bookmark category CudaHostAnalyzer stamps on every address it touches. */
	private static final String CUDA_CATEGORY = "CUDA";

	public void run() throws Exception {
		String langId = currentProgram.getLanguageID().getIdAsString();
		boolean device = SassLanguages.smOf(langId) >= 0;
		if (device) {
			// Expected: the device half is read back this way. It carries plate
			// comments and bookmarks, never external references of its own.
			println("CUDANOTE " + currentProgram.getName() + " is a device program (" + langId
				+ "); reporting the annotations written into it.");
		} else if (!CudaKernelLink.isCudaHost(currentProgram)) {
			println("CUDANOTE " + currentProgram.getName() + " is not a CUDA host program: no "
				+ CudaKernelLink.REGISTER_FUNCTION + " symbol (statically linked or stripped "
				+ "CUDA runtime), or not 64-bit x86. CudaHostAnalyzer does not apply to it, "
				+ "so the counts below are zero by construction, not by failure.");
		}

		// Every address the analyzer annotated -- and the set of origins that makes an
		// external reference below a device link rather than an import.
		Set<Address> annotated = new HashSet<>();
		int n = 0;
		Iterator<Bookmark> it =
			currentProgram.getBookmarkManager().getBookmarksIterator(BookmarkType.ANALYSIS);
		while (it.hasNext()) {
			Bookmark b = it.next();
			if (!CUDA_CATEGORY.equals(b.getCategory())) {
				continue;
			}
			Address a = b.getAddress();
			annotated.add(a);
			Symbol s = currentProgram.getSymbolTable().getPrimarySymbol(a);
			// The plate comment carries the human-readable half of the mapping;
			// flatten it onto the line so one grep shows what the listing shows.
			String plate = currentProgram.getListing().getComment(CommentType.PLATE, a);
			println("CUDALINK " + a + "\t" + (s == null ? "-" : s.getName())
				+ "\t" + b.getComment()
				+ "\t" + (plate == null ? "<no plate comment>" : plate.replace('\n', '|')));
			n++;
		}

		int x = 0;
		int other = 0;
		for (Reference r : currentProgram.getReferenceManager().getExternalReferences()) {
			if (!annotated.contains(r.getFromAddress())) {
				other++;               // an ordinary import: counted, not reported
				continue;
			}
			ExternalLocation loc = ((ExternalReference) r).getExternalLocation();
			println("CUDAXREF " + r.getFromAddress() + " -> " + loc.getLibraryName()
				+ ":" + loc.getLabel() + " @ " + loc.getAddress());
			x++;
		}

		// otherExternalRefs is reported so the number is visible but cannot be mistaken
		// for a CUDA one -- reading it as a link is the bug this script had.
		println("CUDASUMMARY program=" + currentProgram.getName()
			+ " language=" + langId
			+ " bookmarks=" + n + " externalRefs=" + x + " otherExternalRefs=" + other);
	}
}
