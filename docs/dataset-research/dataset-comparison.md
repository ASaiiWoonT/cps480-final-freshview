\# FreshView Dataset Research



\## Dataset 1: Fruits-360



\- Source: Fruits-360 100×100 GitHub repository; the README identifies version 2026.10.27.0. 

\- Number of images: 200,201 total: 150,179 training and 50,022 test images, according to that README version.

\- Fruit categories: The repository lists fruit classes and varieties, including apples, bananas, cherries, grapes, pears, and strawberries. It reports 278 classes across all included types combined—not a separate fruit-only class count.

\- Vegetable categories: Listed examples include beetroot, cabbage, carrot, cauliflower, cucumber, eggplant, peppers, potato, tomato, and zucchini. The README does not report a separate vegetable-only class count. 

\- Image format: JPEG (.jpg).

\- Image resolution: 100 × 100 pixels. 

\- Background type: Objects were extracted from footage and placed against a white background.

\- Multiple viewing angles: Objects were filmed while rotating on a slow motor; filenames also identify rotated images. These are rotation-derived views, not synchronized multi-camera views.

\- License: CC BY-SA 4.0; attribution is required, and adaptations must be shared under the same license.

\- Advantages: Directly organized for image classification, with a fixed resolution, class folders, and many fruit varieties.

\- Disadvantages: The controlled white background differs from typical real-world scenes, and the documented class labels distinguish object types/varieties rather than apple deterioration states.



\## Dataset 2: COCO



\- Source: Common Objects in Context (COCO), the dataset’s official website.

\- Relevant categories: The standard 80 object categories include apple, banana, orange, carrot, and broccoli.

\- Annotation format: COCO annotations use JSON. Instance annotations can include bounding boxes and segmentation data; segmentation is represented with polygons or RLE for crowd regions.

\- Background type: Natural, contextual scenes rather than isolated objects on a uniform background; COCO emphasizes object recognition in context.

\- License: COCO annotations and website are CC BY 4.0. The Consortium does not own the image copyrights; image use must follow the applicable Flickr terms and image rights.

\- Advantages: Supports detection and instance segmentation, and includes relevant fruit and vegetable classes.

\- Disadvantages: Only a subset of the 80 categories is fruit or vegetable, and COCO’s documented categories are not deterioration labels. 



\## Dataset 3: Open Images



\- Source: Open Images V7, the official dataset site.

\- Relevant categories: The class listing includes Apple, Banana, Orange, Fruit, and other fruit and vegetable labels. 

\- Annotation format: Image-level labels and bounding boxes are provided in CSV files; instance masks are PNG files with accompanying CSV metadata.

\- Background type: Images retain varied, real-world scenes; the documentation notes images come from their original destination websites.

\- License: Image information includes a license field for each image. Check the individual image’s recorded license rather than assuming one blanket license applies to every image.

\- Advantages: Provides image-level labels, boxes, and instance masks across a broad dataset; the official site reports 9,178,275 total images and a densely annotated subset of 1.9 million images.

\- Disadvantages: Annotation type and class coverage vary by image; the official documentation lists masks for 350 classes, so verify the target fruit class is available for the specific task before selecting a subset.



\## Final Recommendation



\- Classification dataset: Fruits-360 for a controlled fruit-type classification baseline. 

\- Detection dataset: COCO for fruit/vegetable detection using its documented relevant categories and bounding-box annotations

\- Segmentation dataset: COCO for a standard instance-segmentation workflow with documented polygon/RLE annotations.

\- Reason for selection: Fruits-360 is the clearest fit for classification of isolated fruit images, while COCO provides detection and segmentation annotations for relevant produce in contextual scenes. None of these documented label sets establishes apple deterioration labels, so a deterioration classifier will need appropriately labeled deterioration images in addition to—or instead of—these general-purpose datasets. 

