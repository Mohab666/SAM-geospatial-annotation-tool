"""
InteractiveUIMixin: the OpenCV-based interactive event loop (mouse/keyboard
handling), the new-class creation dialog, and the top-level run() loop that
ties the whole annotation session together.
"""
import time
import logging

import cv2
import numpy as np

from ..constants import MAX_CLASSES


class InteractiveUIMixin:
    def _handle_mouse_events(self, event, x, y, flags, param):
        try:
            if not hasattr(self, 'image') or self.image is None:
                return

            if not (0 <= x < self.image.shape[1] and 0 <= y < self.image.shape[0]):
                return

            if event == cv2.EVENT_LBUTTONDOWN:
                click_time = time.time()
                if self.mode == "point":
                    if self.point_mode == "add":
                        mask, score = self.predict_mask(input_point=np.array([[x, y]]))
                        if mask is not None:
                            if self.update_overlay(mask, confidence=score):
                                cv2.imshow("SAM Interactive", self.segmentation_overlay)
                                print(f"Segmentation processed in: {time.time() - click_time:.2f}s")
                    else:
                        self._remove_mask_at_point(x, y)
                        print(f"Removal processed in: {time.time() - click_time:.2f}s")

                elif self.mode == "box":
                    self.box_start = (x, y)

            elif event == cv2.EVENT_MOUSEMOVE and self.mode == "box" and self.box_start is not None:
                temp = self.segmentation_overlay.copy()
                color = (0, 0, 255) if self.box_mode == "remove" else (0, 255, 0)
                x1, y1 = self.box_start
                x2, y2 = x, y
                cv2.rectangle(temp, (min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2)), color, 2)
                cv2.imshow("SAM Interactive", temp)

            elif event == cv2.EVENT_LBUTTONUP and self.mode == "box" and self.box_start is not None:
                x1, y1 = self.box_start
                x2, y2 = x, y
                box = np.array([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])

                if self.box_mode == "add":
                    mask, score = self.predict_mask(input_box=box)
                    if mask is not None:
                        if self.update_overlay(mask, confidence=score):
                            cv2.imshow("SAM Interactive", self.segmentation_overlay)
                else:
                    self._remove_mask_in_box(box)
                self.box_start = None

        except Exception as e:
            logging.error(f"Mouse event error: {str(e)}", exc_info=True)
            print("Mouse event error! Technical details saved in tool_errors.log")

    def _add_new_class(self):
        try:
            if len(self.classes) >= MAX_CLASSES:
                print(f"Maximum number of classes ({MAX_CLASSES}) reached")
                return

            new_id = max(self.classes.keys()) + 1 if self.classes else 1

            win_height = min(400, self.image.shape[0])
            win_width = min(600, self.image.shape[1])
            input_display = np.zeros((win_height, win_width, 3), dtype=np.uint8)

            class_name = ""
            while True:
                temp = input_display.copy()
                cv2.putText(temp, f"Class {new_id} Name:", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
                cv2.putText(temp, class_name, (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(temp, "Press ENTER when done", (10, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(temp, "BACKSPACE to delete", (10, 140),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.imshow("Add New Class", temp)

                key = cv2.waitKey(0)
                if key == 13:  # Enter
                    if class_name:
                        break
                elif key == 8:  # Backspace
                    class_name = class_name[:-1]
                elif 32 <= key <= 126:  # Printable characters
                    class_name += chr(key)
                elif key == 27:  # ESC
                    cv2.destroyWindow("Add New Class")
                    return

            color = [0, 0, 0]
            color_idx = 0
            color_names = ["Red", "Green", "Blue"]
            current_input = ""

            while color_idx < 3:
                temp = input_display.copy()
                cv2.putText(temp, f"Set {color_names[color_idx]} (0-255):",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

                display_value = current_input if current_input else str(color[color_idx])
                cv2.putText(temp, display_value, (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(temp, "Type value (0-255):", (10, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(temp, "ENTER: Confirm", (10, 140),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(temp, "BACKSPACE: Delete", (10, 170),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.imshow("Add New Class", temp)

                key = cv2.waitKey(0)

                if key == 13:  # Enter - confirm
                    if current_input:
                        val = int(current_input)
                        if 0 <= val <= 255:
                            color[color_idx] = val
                            color_idx += 1
                            current_input = ""
                    else:
                        color_idx += 1
                elif key == 8:  # Backspace
                    if current_input:
                        current_input = current_input[:-1]
                    else:
                        color[color_idx] = 0
                elif 48 <= key <= 57:  # Number keys
                    current_input += chr(key)
                    if len(current_input) > 3:
                        current_input = current_input[:3]
                    if current_input and int(current_input) > 255:
                        current_input = "255"
                elif key == 27:  # ESC
                    cv2.destroyWindow("Add New Class")
                    return

            self.classes[new_id] = {
                "name": class_name,
                "color": (color[0], color[1], color[2]),
                "alpha": 0.4
            }

            cv2.destroyWindow("Add New Class")
            print(f"Added class {new_id}: {class_name} (RGB: {color})")

        except Exception as e:
            logging.error(f"Failed to add class: {str(e)}", exc_info=True)
            print("Failed to add class! Technical details saved in tool_errors.log")
            cv2.destroyWindow("Add New Class")

    def run(self):
        try:
            if not hasattr(self, 'segmentation_overlay') or self.segmentation_overlay is None:
                raise ValueError("No image loaded for segmentation")

            cv2.namedWindow("SAM Interactive", cv2.WINDOW_NORMAL)
            cv2.imshow("SAM Interactive", self.segmentation_overlay)
            cv2.setMouseCallback("SAM Interactive", self._handle_mouse_events)

            print("\nControls:")
            print("- Left Click: Add/remove point/draw box")
            print("- Ctrl+Z: Undo last action")
            print("- Keys: b=box mode, p=point mode")
            print("        d=toggle delete mode for current tool")
            print("        c=delete all objects of current class (with confirmation)")
            print("        n=new class, e=export, r=reset, ESC=exit")
            print("- Number keys: Select class (1-9)")

            while True:
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                elif key == 26:  # Ctrl+Z
                    self.undo_last_action()
                elif key == ord('b'):
                    self.mode = "box"
                    self.box_start = None
                    print(f"Box mode ({self.box_mode}): Click and drag to draw a box")
                elif key == ord('p'):
                    self.mode = "point"
                    print(f"Point mode ({self.point_mode}): Click to add/remove points")
                elif key == ord('d'):
                    self._toggle_delete_mode()
                elif key == ord('c'):
                    self._remove_all_objects_of_class(self.current_class_id)
                elif ord('1') <= key <= ord('9'):
                    class_id = key - ord('0')
                    if class_id in self.classes:
                        self.current_class_id = class_id
                        print(f"Selected class {class_id}: {self.classes[class_id]['name']}")
                elif key == ord('n'):
                    self._add_new_class()
                elif key == ord('e'):
                    print("Export options: 1=Visual, 2=Labels, 3=CSV, 4=COCO, 5=Pascal VOC, 6=All")
                    export_key = cv2.waitKey(0) & 0xFF
                    if export_key == ord('1'):
                        self.export_masks(format='visual')
                    elif export_key == ord('2'):
                        self.export_masks(format='labels')
                    elif export_key == ord('3'):
                        self.export_masks(format='csv')
                    elif export_key == ord('4'):
                        self.export_masks(format='coco')
                    elif export_key == ord('5'):
                        self.export_masks(format='pascal')
                    elif export_key == ord('6'):
                        self.export_masks(format='all')
                elif key == ord('r'):
                    print("Press 'y' to confirm resetting all segmentations")
                    if cv2.waitKey(0) & 0xFF == ord('y'):
                        self.segmentation_overlay = self.image_display.copy()
                        self.class_mask.clear()
                        self.combined_mask = None
                        if self.label_map is not None:
                            self.label_map.fill(0)
                            self.class_stats.clear()
                        self.mask_history.clear()
                        self._state_cache.clear()
                        cv2.imshow("SAM Interactive", self.segmentation_overlay)
                        print("Reset all segmentations")
                    else:
                        print("Reset canceled")

            cv2.destroyAllWindows()
            self.unload_model()

        except Exception as e:
            logging.error(f"Runtime error: {str(e)}", exc_info=True)
            print(f"Runtime error! Technical details saved in tool_errors.log")
            cv2.destroyAllWindows()
            self.unload_model()
