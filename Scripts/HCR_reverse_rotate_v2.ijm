source_dir = getDirectory("Source Directory");
target_dir = getDirectory("Target Directory");

list = getFileList(source_dir);
list = Array.sort(list);

for (i=0; i<list.length; i++){

    fileinput = source_dir + list[i];
    
    cleanName = replace(list[i], " - ", "|");
    parts = split(cleanName, "|");
	batch_id = parts[0];
	fish_id = parts[1];
	print(batch_id);
	print(fish_id);
	fish_id = substring(fish_id, 0, lengthOf(fish_id)-5);
	
    //batch_id = substring(cleanName, 0, 10);
    //fish_id = substring(cleanName, 13, lengthOf(cleanName)-5);

    fileoutput = target_dir + batch_id + "_" + fish_id + ".nii";

    // Open image
    open(fileinput);
    selectImage(list[i]);

    // Reverse the order of the Z-stack
    run("Reverse");

    // Rotate all slices 90 degrees to the left
    run("Rotate 90 Degrees Left");

    // Save as NIfTI
    run("NIfTI-1", "save=" + fileoutput);

    close();
}

print("Finished processing " + list.length + " files.");

