<h2>TensorFlow-FlexUNet-Image-Segmentation-Fetal-Abdominal-Structures-Ultrasound (2026/08/27)</h2>
Sarah T.  Arai<br>
Software Laboratory antillia.com<br><br>
This is the first experiment of Image Segmentation for <b>Fetal Abdominal Structures Ultrasound</b> 
</a> based on our <a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
TensorFlow-FlexUNet-Image-Segmentation-Model</a> 
(TensorFlow Flexible UNet Image Segmentation Model for Multiclass) , 
and a 512x384 pixels downscaled PNG
<a href="https://drive.google.com/file/d/1APRrxJRpEw7IbYzpjaWm1PfNITQKkDdK/view?usp=sharing">
<b>Fetal-Abdominal-Structures-ImageMask-Dataset.zip</b></a> (<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>) with colorized masks, which was derived by us from <br><br>
<a href="https://www.kaggle.com/datasets/orvile/fetal-abdominal-structures-segmentation-dataset/data">
 <b>Fetal Abdominal Structures Segmentation Dataset
</b></a> by Orvile.
 <br><br>
<hr>
<b>Actual Image Segmentation for Fetal Abdominal Structures Ultrasound Images of 512x384 pixels </b><br>
As shown below, the inferred masks predicted by our segmentation model trained on the dataset appear similar to the 
ground truth masks, but differ in the details.
<br><br>
<b>class_color_map = {Artery: cyan, Liver: yellow, Stomach: mazenta, Vein: dark_red}</b>
<br><br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/images/10005.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/masks/10005.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test_output/10005.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/images/10555.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/masks/10555.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test_output/10555.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/images/10970.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/masks/10970.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test_output/10970.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>1  Dataset Citation</h3>
The dataset used here was derived from <br><br>
<a href="https://www.kaggle.com/datasets/orvile/fetal-abdominal-structures-segmentation-dataset/data">
 <b>Fetal Abdominal Structures Segmentation Dataset Using Ultrasonic Images</b></a>
<br>  by Orvile.
 <br><br>
The following explanation (excerpt) was taken from the website above.
<br><br>
<b>About Dataset</b><br>
<b>Description</b><br>
Ultrasound images were acquired using Siemens Acuson, Voluson 730 (GE Healthcare Ultrasound), or 
Philips-EPIQ Elite (Philips Healthcare Ultrasound) equipment, equipped with 2–9 MHz curved linear transducers.
 For validation, the ultrasound presets excluded post-processing options such as image smoothing, 
 zoom, calipers, pointers, or Doppler measurements. Tissue harmonic imaging and adjustments to settings 
 like frequency, gain, and focus were at the discretion of the performing physician. <br>
Images were digitally stored in the original Digital Imaging and Communication in Medicine (DICOM) 
format for offline analysis.
<br><br>
A rigorous quality control process, overseen by two team members, ensured that images with calipers or 
evident acoustic shadows from bony structures were excluded. Only images meeting these strict quality 
criteria proceeded to the next phase.
<br><br>
Expert clinicians utilized specialized software, specifically version 5.2.2 of 3D Slicer, 
to process selected DICOM images. This software streamlined the segmentation of abdominal structures, 
emphasizing key components like the abdominal aorta artery, 
intrahepatic umbilical vein, stomach, and maximizing liver area for in-depth analysis.
<br><br>
Da Correggio, Karine Souza; Noya Galluzzo, Roberto; Santos, Luís Otávio; Soares Muylaert Barroso, <br>
Felipe; Zimmermann Loureiro Chaves, Thiago; Sherlley Casimiro Onofre, Alexandre; von Wangenheim, Aldo (2023), <br>
"Fetal Abdominal Structures Segmentation Dataset Using Ultrasonic Images”, <br>
Mendeley Data, V1, doi: 10.17632/4gcpm9dsc3.1
<br><br>
<b>License</b><br>
<a href="https://creativecommons.org/licenses/by/4.0/">Attribution 4.0 International (CC BY 4.0)</a>
<br>
<br>
<h3>
2 Fetal-Abdominal-Structures ImageMask Dataset
</h3>
<h3>
2.1 Download ImageMask Dataset
</h3>
 If you would like to train this Fetal-Abdominal-Structures Segmentation model by yourself,
please down load our dataset <a href="https://drive.google.com/file/d/1APRrxJRpEw7IbYzpjaWm1PfNITQKkDdK/view?usp=sharing">
<b>Fetal-Abdominal-Structures-ImageMask-Dataset.zip</b>
</a> (<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>) on Google Drive,
expand the downloaded, and put it under <b>./dataset/</b> to be.
<pre>
./dataset
└─Fetal-Abdominal-Structures
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
         ├─images
         └─masks
</pre>
<br>
<b>Fetal-Abdominal-Structures Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/Fetal-Abdominal-Structures_Statistics.png" width="512" height="auto"><br>
<br>
As shown above, the number of images of train and valid datasets is large enough to use as the training set for our segmentation model.
<br><br>
<h3>
2.2 Train Sample Images and Masks
</h3>
<b>Train_sample images</b><br>
<img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train_sample_masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/asset/train_masks_sample.png" width="1024" height="auto">
<br>
<h3>
3 Train TensorFlowFlexUNet Model
</h3>
 We trained Fetal-Abdominal-Structures TensorflowFlexUNet Model by using the following
<a href="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
This simply runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>

<b>Model parameters</b><br>
Defined a small <b>base_filters=16</b> and a large <b>base_kernels=(11,11)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet.py</a> 
and a <b>large num_layers=8</b> (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
image_width    = 512
image_height   = 512
image_channels = 3
input_normalize = True
normalization  = False
num_classes    = 5
base_filters   = 16
base_kernels  = (11,11)
num_layers    = 8
dropout_rate   = 0.04
dilation       = (1,1)
</pre>

<b>Learning rate</b><br>
Defined a small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>

<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and "dice_coef_multiclass".<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b >Learning rate reducer callback</b><br>
Enabled the learning_rate_reducer callback and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.4
reducer_patience   = 4
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with patience parameter.
<pre>
[train]
patience      = 10
</pre>
<b></b><br>
<b>RGB color map</b><br>
RGB color map dict for Fetal-Abdominal-Structures 1+4 classes.<br>
<pre>
[mask]
mask_file_format = ".png"
; Fetal-Abdominal-Structures 1+4
;   Background: black, Artery: cyan, Liver: yellow, Stomach: mazenta, Vein: dark_red
rgb_map = {(0, 0, 0):0,(0,255,255):1, (255,255,9):2, (255,0,255):3, (180,20,20):4}       
</pre>
<b>Epoch change inference callbacks</b><br>
Enabled epoch_change_infer callback.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
epoch_changeinfer        = False
epoch_changeinfer_dir    = "./epoch_changeinfer"
num_infer_images         = 6
</pre>
By using this epoch_change_infer callback, on every epoch_change, the inference procedure can be called
 for 6 images in <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> <br> 
<b>Epoch_change_inference output at starting (1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at middle-point (17,18,19)</b><br>
<img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/asset/epoch_change_infer_at_middlepoint.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at ending (36,37,38)</b><br>
<img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>

<br>
In this experiment, the training process was stopped at epoch 38 by EarlyStoppingCallback.<br><br>
<img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/asset/train_console_output_at_epoch38.png" width="1024" height="auto"><br>
<br>
<a href="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/eval/train_metrics.png" width="520" height="auto"><br>

<br>
<a href="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/eval/train_losses.png" width="520" height="auto"><br>
<br>
<h3>
4 Evaluation
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures</b> folder,
and run the following bat file to evaluate the TensorFlowFlexUNet model for Fetal-Abdominal-Structures.<br>
<pre>
>./2.evaluate.bat
</pre>
This simply runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetEvaluator.py  ./train_eval_infer.config
</pre>
Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/asset/evaluate_console_output_at_epoch38.png" width="1024" height="auto">
<br><br>Image-Segmentation-Fetal-Abdominal-Structures

<a href="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_crossentropy) for this Fetal-Abdominal-Structures/test was not very low, and dice_coef_multiclass was not high, as shown below.
<br>
<pre>
categorical_crossentropy,0.0372
dice_coef_multiclass,0.9829
</pre>
<br>
<h3>5 Inference</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures</b> folder
and run the following bat file to infer segmentation regions for images using the trained TensorFlowFlexUNet model 
for Fetal-Abdominal-Structures.<br>
<pre>
>./3.infer.bat
</pre>
This simply runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/asset/mini_test_masks.png" width="1024" height="auto"><br>
<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks for  Fetal Abdominal Structures Ultrasound Images of 512x384 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained on the dataset appear similar to the 
ground truth masks, but differ in the details.
<br><br>
<b>class_color_map = {Artery: cyan, Liver: yellow, Stomach: mazenta, Vein: dark_red}</b>
<br>
<br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/images/10053.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/masks/10053.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test_output/10053.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/images/10364.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/masks/10364.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test_output/10364.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/images/10555.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/masks/10555.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test_output/10555.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/images/10682.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/masks/10682.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test_output/10682.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/images/10970.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/masks/10970.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test_output/10970.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/images/11373.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test/masks/11373.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Fetal-Abdominal-Structures/mini_test_output/11373.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
References
</h3>
<b>1. SEG-FAUSP: Anatomical Structure Segmentation of the Standard Sections of Fetal Abdominal Ultrasounds</b><br>
Jianhui Chen, Peizhong Liu, Xiaying Yang, Xiaoling Wang, Xiuming Wu, Zhonghua Liu and Shunlan Liu<br>
<a href="https://www.mdpi.com/2306-5354/13/4/403">
https://www.mdpi.com/2306-5354/13/4/403
</a>
<br><br>
<b>2. FUSQA: Fetal Ultrasound Segmentation Quality Assessment</b><br>
Sevim Cengiz, Ibrahim Almakky, Mohammad Yaqub <br>
<a href="https://proceedings.mlr.press/v227/cengiz24a/cengiz24a.pdf">
https://proceedings.mlr.press/v227/cengiz24a/cengiz24a.pdf
</a>
<br><br>
<b>3. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model</a>
<br>
<br>
