offset = 0; // use this to add to the 'fish number' output in the file name
// set to 0 if no offset required

setBatchMode(true);

source_dir = getDirectory("Source Directory");
target_dir = getDirectory("Target Directory");


list = getFileList(source_dir);
list = Array.sort(list);

  for (i=0; i<list.length/2 + 1; i++) {
  	j = 2*i;
  	Tile1Image = source_dir + list[j];
  	Tile2Image = source_dir + list[j+1];
  	print('stitch input:');
  	print(Tile1Image);
  	print(Tile2Image);
	FilePrefix = replace(list[j], "Series", "|");
  	FilePrefix = split(FilePrefix, "|");
  	FilePrefix = FilePrefix[0];
  	print(FilePrefix);
	run("Bio-Formats Importer", "open='"+ Tile1Image +"' color_mode=Default view=Hyperstack stack_order=XYCZT");
	setMinAndMax(0, 65535);
	rename("Tile1"); 
	run("Bio-Formats Importer", "open='"+ Tile2Image +"' color_mode=Default view=Hyperstack stack_order=XYCZT");
	setMinAndMax(0, 65535);
	rename("Tile2");

	getVoxelSize(width, height, depth, unit);
	
	run("Pairwise stitching", "first_image='"+"Tile1"+"' second_image='"+"Tile2"+"' fusion_method=[Linear Blending] check_peaks=5 compute_overlap x=0.0000 y=0.0000 z=0.0000 registration_channel_image_1=[Average all channels] registration_channel_image_2=[Average all channels]");



	setVoxelSize(width, height, depth, unit);
	run("Add...", "value=1");
	
        rename("StitchedTiles"); // 
	run("Split Channels");
	print(nImages);

	if (nImages == 5) { // three channels plus the original two OIBs
	
		selectWindow("C3-StitchedTiles"); // select the X Channel
		
		saveName = target_dir + FilePrefix + "_01.nrrd"; // assign Y suffix number
		run("Reverse");
		run("Nrrd ... ", "nrrd=[saveName]");
		close();
		
		selectWindow("C2-StitchedTiles");
	
		saveName = target_dir + FilePrefix + "_02.nrrd";
		run("Reverse");
		run("Nrrd ... ", "nrrd=[saveName]");
		close();
		
		selectWindow("C1-StitchedTiles");
	
		saveName = target_dir + FilePrefix +  "_03.nrrd";
		run("Reverse");
		run("Nrrd ... ", "nrrd=[saveName]");
		close();
		} 
	else if (nImages == 4){

		selectWindow("C2-StitchedTiles");
	
		saveName = target_dir + FilePrefix + "_01.nrrd";
		run("Reverse");
		run("Nrrd ... ", "nrrd=[saveName]");
		close();
		
		selectWindow("C1-StitchedTiles");
	
		saveName = target_dir + FilePrefix + "_02.nrrd";
		run("Reverse");
		run("Nrrd ... ", "nrrd=[saveName]");
		close();

		
		
	}
	else{
		exit("ERROR: not a 2 or 3 channel image");
	}

	while (nImages > 0){
		close();
		}
	run("Collect Garbage");

  }
setBatchMode(false);
