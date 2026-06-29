"""
ExportMixin: multi-format annotation export (methodology 3.8).

export_masks is the top-level entry point; _generate_coco_annotation and
_generate_pascal_voc_annotation implement the COCO (3.8.3) and Pascal VOC
(3.8.4) format-specific annotation builders it calls into.
"""
import csv
import json
import os
import xml.etree.ElementTree as ET
from datetime import datetime
import logging

import cv2
import numpy as np
from pycocotools import mask as coco_mask


class ExportMixin:
    def _generate_coco_annotation(self, image_id, annotation_id):
        try:
            coco_annotations = []

            if self.label_map is None or not np.any(self.label_map > 0):
                return coco_annotations

            for class_id in np.unique(self.label_map):
                if class_id == 0:
                    continue

                class_mask = (self.label_map == class_id).astype(np.uint8)
                num_labels, labels = cv2.connectedComponents(class_mask)

                for instance_id in range(1, num_labels):
                    instance_mask = (labels == instance_id).astype(np.uint8)
                    rle = coco_mask.encode(np.asfortranarray(instance_mask))
                    rle['counts'] = rle['counts'].decode('utf-8')
                    area = float(coco_mask.area(rle))
                    bbox = coco_mask.toBbox(rle).tolist()

                    annotation = {
                        "id": int(annotation_id),
                        "image_id": int(image_id),
                        "category_id": int(class_id),
                        "segmentation": rle,
                        "area": area,
                        "bbox": bbox,
                        "iscrowd": 0
                    }

                    coco_annotations.append(annotation)
                    annotation_id += 1

            return coco_annotations
        except Exception as e:
            logging.error(f"Error generating COCO annotations: {str(e)}", exc_info=True)
            print("Failed to generate COCO annotations! Technical details saved in tool_errors.log")
            return []

    def _generate_pascal_voc_annotation(self, image_filename, image_shape):
        try:
            annotation = ET.Element("annotation")
            ET.SubElement(annotation, "folder").text = os.path.dirname(self.image_path)
            ET.SubElement(annotation, "filename").text = image_filename

            source = ET.SubElement(annotation, "source")
            ET.SubElement(source, "database").text = self.dataset_source
            ET.SubElement(source, "annotation").text = "SAM Interactive"

            size = ET.SubElement(annotation, "size")
            ET.SubElement(size, "width").text = str(image_shape[1])
            ET.SubElement(size, "height").text = str(image_shape[0])
            ET.SubElement(size, "depth").text = str(image_shape[2] if len(image_shape) > 2 else 3)

            ET.SubElement(annotation, "segmented").text = "1"

            if self.label_map is not None and np.any(self.label_map > 0):
                for class_id in np.unique(self.label_map):
                    if class_id == 0:
                        continue

                    class_name = self.classes[class_id]["name"]
                    class_mask = (self.label_map == class_id).astype(np.uint8)
                    contours, _ = cv2.findContours(class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    for contour in contours:
                        epsilon = 0.002 * cv2.arcLength(contour, True)
                        approx = cv2.approxPolyDP(contour, epsilon, True)

                        if cv2.contourArea(approx) < 10:
                            continue

                        obj = ET.SubElement(annotation, "object")
                        ET.SubElement(obj, "name").text = class_name
                        ET.SubElement(obj, "pose").text = "Unspecified"
                        ET.SubElement(obj, "truncated").text = "0"
                        ET.SubElement(obj, "difficult").text = "0"

                        x, y, w, h = cv2.boundingRect(contour)
                        bbox = ET.SubElement(obj, "bndbox")
                        ET.SubElement(bbox, "xmin").text = str(x)
                        ET.SubElement(bbox, "ymin").text = str(y)
                        ET.SubElement(bbox, "xmax").text = str(x + w)
                        ET.SubElement(bbox, "ymax").text = str(y + h)

                        polygon = ET.SubElement(obj, "polygon")
                        for point in approx.squeeze():
                            ET.SubElement(polygon, "x").text = str(point[0])
                            ET.SubElement(polygon, "y").text = str(point[1])

            return annotation
        except Exception as e:
            logging.error(f"Error generating Pascal VOC annotations: {str(e)}", exc_info=True)
            print("Failed to generate Pascal VOC annotations! Technical details saved in tool_errors.log")
            return ET.Element("annotation")

    def export_masks(self, output_dir=None, format='visual'):
        try:
            if output_dir is None:
                output_dir = os.path.dirname(self.image_path) if hasattr(self, 'image_path') else "."

            os.makedirs(output_dir, exist_ok=True)

            base_name = os.path.splitext(os.path.basename(self.image_path))[0] if hasattr(self, 'image_path') else "segmentation"
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            # Prepare metadata
            metadata = {
                "project": self.project_name,
                "annotator": self.annotator_id,
                "dataset_source": self.dataset_source,
                "acquisition_date": self.acquisition_date,
                "labeling_date": datetime.now().strftime("%Y-%m-%d"),
                "dataset_split": self.dataset_split,
                "image_path": self.image_path if hasattr(self, 'image_path') else None,
                "image_meta": {
                    'is_geospatial': self.image_meta['is_geospatial'],
                    'original_crs': str(self.image_meta['original_crs']) if self.image_meta['original_crs'] else None,
                    'transform': list(self.image_meta['transform']) if self.image_meta['transform'] is not None else None,
                    'original_shape': list(self.image_meta['original_shape']) if self.image_meta.get('original_shape') is not None else None
                },
                "classes": {},
                "label_map_description": "Pixel values: 0=background, " +
                                         ", ".join(f"{cid}={cls['name']}" for cid, cls in sorted(self.classes.items())),
                "processing_scale_factor": self._scale_factor
            }

            class_balance = self.calculate_class_balance()
            for cid, cls in self.classes.items():
                metadata["classes"][cid] = {
                    "name": cls["name"],
                    "color": cls["color"],
                    **class_balance.get(cid, {})
                }

            exported_files = []

            # Export visual mask
            if format in ['visual', 'all'] and self.combined_mask is not None and np.any(self.combined_mask > 0):
                visual_path = os.path.join(output_dir, f"{base_name}_visual_{timestamp}.png")
                visual_img = cv2.cvtColor(self.combined_mask, cv2.COLOR_GRAY2BGR)
                cv2.imwrite(visual_path, visual_img)
                exported_files.append(visual_path)
                print(f"Exported visual mask to: {visual_path}")

            # Export label map
            if format in ['labels', 'all'] and self.label_map is not None and np.any(self.label_map > 0):
                colored_label_map = np.zeros((self.label_map.shape[0], self.label_map.shape[1], 3), dtype=np.uint8)
                for class_id, props in self.classes.items():
                    mask = (self.label_map == class_id)
                    colored_label_map[mask] = props["color"][::-1]

                label_path = os.path.join(output_dir, f"{base_name}_labels_{timestamp}.png")
                cv2.imwrite(label_path, colored_label_map)
                exported_files.append(label_path)
                print(f"Exported label map to: {label_path}")

            # Export CSV
            if format in ['csv', 'all'] and self.label_map is not None and np.any(self.label_map > 0):
                csv_path = os.path.join(output_dir, f"{base_name}_data_{timestamp}.csv")
                with open(csv_path, 'w', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(['class_id', 'class_name', 'coverage_percent', 'average_confidence', 'instances'])
                    for class_id in np.unique(self.label_map):
                        if class_id == 0:
                            continue
                        class_info = metadata["classes"].get(class_id, {})
                        writer.writerow([
                            class_id,
                            class_info.get("name", "Unknown"),
                            class_info.get("coverage_percent", 0),
                            class_info.get("average_confidence", 0),
                            class_info.get("instances", 0)
                        ])
                exported_files.append(csv_path)
                print(f"Exported CSV data to: {csv_path}")

            # Export COCO
            if format in ['coco', 'all'] and self.label_map is not None and np.any(self.label_map > 0):
                coco_path = os.path.join(output_dir, f"{base_name}_coco_{timestamp}.json")

                coco_data = {
                    "info": {
                        "description": self.project_name,
                        "version": "1.0",
                        "year": int(datetime.now().year),
                        "contributor": self.annotator_id,
                        "date_created": datetime.now().strftime("%Y-%m-%d")
                    },
                    "licenses": [{
                        "id": 1,
                        "name": "Unknown",
                        "url": ""
                    }],
                    "categories": [
                        {
                            "id": int(cid),
                            "name": cls["name"],
                            "supercategory": cls["name"]
                        } for cid, cls in self.classes.items()
                    ],
                    "images": [{
                        "id": 1,
                        "file_name": os.path.basename(self.image_path),
                        "width": int(self.image.shape[1]),
                        "height": int(self.image.shape[0]),
                        "date_captured": self.acquisition_date,
                        "license": 1,
                        "coco_url": "",
                        "flickr_url": ""
                    }],
                    "annotations": self._generate_coco_annotation(image_id=1, annotation_id=1)
                }

                with open(coco_path, 'w') as f:
                    json.dump(coco_data, f, indent=2)
                exported_files.append(coco_path)
                print(f"Exported COCO format to: {coco_path}")

            # Export Pascal VOC
            if format in ['pascal', 'all'] and self.label_map is not None and np.any(self.label_map > 0):
                pascal_dir = os.path.join(output_dir, "PascalVOC")
                os.makedirs(pascal_dir, exist_ok=True)

                image_filename = f"{base_name}_{timestamp}.jpg"
                image_path = os.path.join(pascal_dir, image_filename)
                cv2.imwrite(image_path, self.image_display)
                exported_files.append(image_path)

                annotation = self._generate_pascal_voc_annotation(image_filename, self.image.shape)
                annotation_path = os.path.join(pascal_dir, f"{base_name}_{timestamp}.xml")

                tree = ET.ElementTree(annotation)
                tree.write(annotation_path, encoding='utf-8', xml_declaration=True)
                exported_files.append(annotation_path)
                print(f"Exported Pascal VOC format to: {annotation_path}")

            # Export metadata
            metadata_path = os.path.join(output_dir, f"{base_name}_metadata_{timestamp}.json")
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            exported_files.append(metadata_path)
            print(f"Exported metadata to: {metadata_path}")

            return exported_files

        except Exception as e:
            logging.error(f"Export failed: {str(e)}", exc_info=True)
            print(f"Export failed! Technical details saved in tool_errors.log")
            return []
