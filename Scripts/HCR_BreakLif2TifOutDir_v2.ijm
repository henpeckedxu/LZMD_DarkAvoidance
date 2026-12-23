macro "Break up a lif into individual TIFF" {
// open the file manager to select a lif file to break it into TIFFs
// in this case, only the metadata specific to a series will be written
setBatchMode(true);
path = File.openDialog("Select a File");
target_dir = getDirectory("Target Directory");

n_lead_chars = 27;
n_trail_chars = 4;

run("Bio-Formats Macro Extensions");
Ext.setId(path);
Ext.getCurrentFile(file);
Ext.getSeriesCount(seriesCount);

for (s=1; s<=seriesCount; s++) {
// Bio-Formats Importer uses an argument that can be built by concatenate a set of strings
run("Bio-Formats Importer", "open=&path autoscale color_mode=Default view=Hyperstack stack_order=XYCZT series_"+s);
fname = getTitle();
print(fname);
//fname_lead = substring(fname, 0, n_lead_chars);
//fname_tail = substring(fname, lengthOf(fname)-n_trail_chars, lengthOf(fname));
//fname_final = fname_lead + fname_tail + ".tif";
fname = replace(fname, "/", "-");
fname_final = fname + "Series"+s+".tif";
out_path = target_dir + fname_final;
//print(out_path);
saveAs("tiff", out_path);

run("Close All");
run("Collect Garbage");
wait(2000);

    }
setBatchMode(false);
}