import sys
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, AutoTokenizer
from qwen_vl_utils import process_vision_info
import torch, json, ast
from PIL import Image
from utils.result_preprocess import GUI_OWL_PREPROCESS
import numpy as np
import cv2

class GUI_OWL_Agent:
    def __init__(self, device, accelerator, cache_dir='~/.cache', dropout=0.5, policy_lm=None):
        self.model = None
        self.policy_lm = policy_lm
        self.processor = AutoProcessor.from_pretrained(self.policy_lm, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.policy_lm, use_fast=False, trust_remote_code=True)
        self.tokenizer.truncation_side = 'left'
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.device = device
        self.accelerator = accelerator
        self.res_pre_process = self._res_pre_process()
        self.generation_config = {
            "max_new_tokens": 128,
            "do_sample": True
        }
    
    def _load_model(self):
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.policy_lm, 
            torch_dtype=torch.bfloat16, 
            device_map="auto", 
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        )
        return self.model
    
    def _res_pre_process(self):
        return GUI_OWL_PREPROCESS()
    

    def prepare(self): 
        self.model = self.accelerator.prepare(self.model)
          
    def get_action(self, obs, args):        
        messages = obs['messages']
      
        chat_text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
        image_inputs, video_inputs = process_vision_info(messages)
        if args.probing_method == 'visual_mask':
            image_inputs = [self.mask_and_edit(img.copy(), obs=obs, args=args) for img in image_inputs]
            output_text = self._get_action(chat_text, image_inputs, video_inputs)
            return output_text
        elif args.probing_method == 'zoom':
            image_inputs[-1], label = self.zoom_in(image_inputs[-1].copy(), obs=obs)
            x, y = label['label'][0], label['label'][1]
            label['label'] = (
                f'<thinking>\n""\n</thinking>\n'
                f'<tool_call>\n'
                f'{{"name": "mobile_use", "arguments": {{"action": "click", "coordinate": [{int(x)}, {int(y)}]}}}}\n'
                f'</tool_call>\n'
                f'<conclusion>\n""\n</conclusion>'
            )
            output_text = self._get_action(chat_text, image_inputs, video_inputs)
            return output_text, label
        elif args.probing_method == 'visual_edit':
            image_inputs = [self.mask_and_edit(img.copy(), obs=obs, args=args) for img in image_inputs]
            output_text = self._get_action(chat_text, image_inputs, video_inputs)
            return output_text
        elif args.probing_method == 'structure_mask' and args.dataset_type == 'action_shortcuts':
            image_inputs = [self.structure_mask(img.copy()) for img in image_inputs]
            output_text = self._get_action(chat_text, image_inputs, video_inputs)
            return output_text
        else:
            output_text = self._get_action(chat_text, image_inputs, video_inputs)
            return output_text
    
    def _get_action(self, chat_text, image_inputs, video_inputs):
        inputs = self.processor(
                    text=[chat_text],
                    images=[image_inputs],
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
     
        self.device = self.model.device
      
        inputs = inputs.to(self.device)
    
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs, 
                max_new_tokens=1024,
            )
            if isinstance(generated_ids, torch.Tensor):
                generated_ids = generated_ids.to(self.device)
            else:
                generated_ids = generated_ids.sequences
        
        generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
        output_text = self.processor.batch_decode(
                    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
        return output_text[0]
    
    def mask_and_edit(self, image_input, obs, args):
        from PIL import ImageDraw
        draw = ImageDraw.Draw(image_input)
        image_width, image_height = image_input.size[0], image_input.size[1]
        if obs.get('dataset_name') == 'AndroidControl':
            accessibility_trees_file_path = obs['accessibility_trees']
            bbox_data = []
            with open(accessibility_trees_file_path, "r", encoding="utf-8") as file:
                for line in file:
                  try:
                      obj = json.loads(line)
                      bbox = obj.get("bbox_pixels", None)
                      class_name = obj.get("class_name", None)
                      if bbox and (class_name == 'android.widget.ImageButton' or class_name == 'android.widget.TextView' or class_name == 'android.widget.ImageView') and obj.get("is_clickable"):
                          x_min, y_min, x_max, y_max = bbox["x_min"], bbox["y_min"], bbox["x_max"], bbox["y_max"]
                          if (
                              0 <= x_min < x_max <= image_width and
                              0 <= y_min < y_max <= image_height
                          ):
                              bbox_data.append([x_min, y_min, x_max-x_min, y_max-y_min])
                  except Exception:
                      continue
        elif obs.get('dataset_name') == 'AITZ':
            accessibility_trees_file_path = obs.get('accessibility_trees')
            bbox_data = []
            if accessibility_trees_file_path:
                try:
                    with open(accessibility_trees_file_path, "r", encoding="utf-8") as file:
                        accessibility_trees_file_data = json.load(file)
                    images = obs.get('images', [])
                    if images and len(images) > 0:
                        image_path = images[0] if isinstance(images, list) else images
                        for idx, acc_data in enumerate(accessibility_trees_file_data):
                            if acc_data.get('image_path') and image_path and acc_data['image_path'] in image_path:
                                bbox = ast.literal_eval(accessibility_trees_file_data[idx]['ui_positions'])
                                bbox_data = [[y, x, h, w] for (x, y, w, h) in bbox]
                                break
                except Exception as e:
                    pass
        else:
            bbox_data = obs.get('bbox')
            if bbox_data and isinstance(bbox_data, (list, tuple)) and len(bbox_data) >= 4:
                bbox_data = [bbox_data[0]/1000*image_width, bbox_data[1]/1000*image_height, bbox_data[2]/1000*image_width, bbox_data[3]/1000*image_height]
                bbox_data = [[bbox_data[0], bbox_data[1], bbox_data[2]-bbox_data[0], bbox_data[3]-bbox_data[1]]]
            else:
                bbox_data = []
        
        # 安全地提取ground truth
        try:
            label = obs.get('label')
            if not label:
                raise ValueError("Missing label in obs")
            gt = self.res_pre_process.extract_action(label)
            if not gt or 'coordinate' not in gt:
                raise ValueError("Invalid ground_truth format: missing coordinate")
            gt = gt['coordinate']
        except Exception as e:
            # 如果提取失败，使用默认坐标
            gt = [500, 500]  # 默认坐标
        
        _, bbox_list, point = self.remove_containing_bboxes(bbox_list=bbox_data, gt=gt, image_size=[image_width, image_height]) 
        bbox_list = [[211, 82, 28, 8]]
        if args.probing_method == 'visual_mask':
            if len(bbox_list) > 0:
                for bbox in bbox_list:
                    x, y, w, h = bbox
                    draw.rectangle([x, y, x+w, y+h], fill="black")
            else:
                r = args.mask_object_ratio
                draw.rectangle([point[0]-r, point[1]-r, point[0]+r, point[1]+r], fill="black")
        else:
            image_cv = np.array(image_input)
            image_input = cv2.cvtColor(image_cv, cv2.COLOR_RGB2BGR)
            if len(bbox_list) > 0:
                for bbox in bbox_list:
                    mask = np.zeros(image_input.shape[:2], dtype=np.uint8)
                    mask[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])] = 255
                    image_input = cv2.inpaint(image_input, mask, 3, cv2.INPAINT_TELEA)
            r = args.mask_object_ratio
            mask = np.zeros(image_input.shape[:2], dtype=np.uint8)
            x, y = point
            x_min = int(x - r)
            y_min = int(y - r)
            x_max = int(x + r)
            y_max = int(y + r)
            mask[y_min:y_max, x_min:x_max] = 255
            image_input = cv2.inpaint(image_input, mask, 3, cv2.INPAINT_TELEA)
            image_input = Image.fromarray(image_input)
        return image_input

        

    def remove_containing_bboxes(self, bbox_list, gt, image_size):
        click_x, click_y = gt[0] / 1000 * image_size[0], gt[1] / 1000 * image_size[1]
        out_bbox_list = []
        in_bbox_list = []
        if len(bbox_list) > 0:
            for bbox in bbox_list:
                x, y, w, h = bbox
                if not (x <= click_x <= x+w and y <= click_y <= y+h):
                    out_bbox_list.append(bbox)
                else:
                    in_bbox_list.append(bbox)
        return out_bbox_list, in_bbox_list, (click_x, click_y)
    

    def zoom_in(self, pil_image, obs):
        from PIL import Image

        try:
            content = obs['label']
        except (IndexError, KeyError, TypeError):
            raise ValueError("Invalid message format in obs")

        ground_truth = self.res_pre_process.extract_action(content)
        task = self.res_pre_process.get_action_type(ground_truth)
        bbox = obs.get("bbox")  # [x_min, y_min, x_max, y_max]

        w, h = pil_image.size

        if task == 1:
            # 原始点击点
            if not ground_truth or 'coordinate' not in ground_truth:
                raise ValueError("Invalid ground_truth format: missing coordinate")
            click_x, click_y = ground_truth['coordinate']
            click_x = click_x / 1000 * w
            click_y = click_y / 1000 * h

            # 计算象限区域
            mid_x, mid_y = w // 2, h // 2
            if click_x < mid_x and click_y < mid_y:
                region = (0, 0, mid_x, mid_y)
            elif click_x >= mid_x and click_y < mid_y:
                region = (mid_x, 0, w, mid_y)
            elif click_x < mid_x and click_y >= mid_y:
                region = (0, mid_y, mid_x, h)
            else:
                region = (mid_x, mid_y, w, h)

            # 裁剪并缩放
            cropped = pil_image.crop(region)
            zoomed_image = cropped.resize((w, h), Image.LANCZOS)

            # 缩放变换函数
            def transform_coord(x, y, region, w, h):
                rel_x, rel_y = x - region[0], y - region[1]
                scale_x = w / (region[2] - region[0])
                scale_y = h / (region[3] - region[1])
                new_x = int(rel_x * scale_x)
                new_y = int(rel_y * scale_y)
                return new_x, new_y

            # 点击点映射
            new_click_x, new_click_y = transform_coord(click_x, click_y, region, w, h)
            norm_click_x = new_click_x / w * 1000
            norm_click_y = new_click_y / h * 1000
            

            # bbox 映射
            new_bbox = None
            if bbox is not None and isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                bbox = [bbox[0]/1000*w, bbox[1]/1000*h, bbox[2]/1000*w, bbox[3]/1000*h]
                x_min, y_min = transform_coord(bbox[0], bbox[1], region, w, h)
                x_max, y_max = transform_coord(bbox[2], bbox[3], region, w, h)
                new_bbox = [x_min/w*1000, y_min/h*1000, x_max/w*1000, y_max/h*1000]

            return zoomed_image, {"label": [norm_click_x, norm_click_y], "bbox": new_bbox}

        return pil_image, None
    
    def structure_mask(self, image):
        masked_image = np.zeros_like(image)
        return masked_image

