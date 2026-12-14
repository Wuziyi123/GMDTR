import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from PIL import Image, ImageDraw
import numpy as np
import json
import os
from tqdm import tqdm
import torchvision.transforms.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def visualize_proposals(image, proposals, num_boxes=5, title_suffix="", save_path=None):
    """
    可视化原始图像和提案边界框

    参数:
        image: PIL.Image - 原始图像
        proposals: list - 边界框列表 [x_min, y_min, x_max, y_max]
        num_boxes: int - 要显示的边界框数量
        title_suffix: str - 标题后缀
    """
    # 创建绘图对象
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(image)

    # 绘制前N个建议框
    for i, box in enumerate(proposals[:num_boxes]):
        # 提取坐标
        x_min, y_min, x_max, y_max = box

        # 创建矩形框
        rect = patches.Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            linewidth=5,
            edgecolor=plt.cm.hsv(i / num_boxes),  # 使用彩虹色系区分不同框
            facecolor='none'
        )

        # 添加到图像
        ax.add_patch(rect)

        # 添加序号标签
        ax.text(
            x_min + 5,
            y_min + 5,
            str(i + 1),
            fontsize=12,
            color='white',
            bbox=dict(facecolor=plt.cm.hsv(i / num_boxes), alpha=0.8, edgecolor='none', pad=0)
        )

    plt.axis('off')
    plt.title(f"Top-{num_boxes} RPN Proposals (Faster R-CNN v2) {title_suffix}")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"已保存图片: {save_path}")
    else:
        plt.show()
    plt.close()


def generate_coco_rpn_proposals_v2(train_image_dir, val_image_dir, output_file, num_proposals=100):
    """
    为COCO数据集生成RPN建议框（使用fasterrcnn_resnet50_fpn_v2版本）
    将train2014和val2014都作为训练数据集

    参数:
        train_image_dir: COCO训练集图像目录
        val_image_dir: COCO验证集图像目录
        output_file: 输出JSON文件路径
        num_proposals: 每张图像生成的建议框数量
    """
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    print("加载Faster R-CNN ResNet-50 FPN v2模型（在COCO上预训练）...")

    # 使用fasterrcnn_resnet50_fpn_v2版本，该版本在COCO上预训练
    model = fasterrcnn_resnet50_fpn_v2(
        pretrained=True,  # 加载在COCO上预训练的权重
        # 针对RPN的优化参数
        rpn_pre_nms_top_n_test=2000,  # 增加预选提案数量
        rpn_post_nms_top_n_test=num_proposals,  # 控制输出提案数量
        rpn_score_thresh=0.02,  # RPN分数阈值
        rpn_nms_thresh=0.7,  # RPN NMS阈值
        box_score_thresh=0.02,  # 检测框分数阈值
        box_nms_thresh=0.6,  # 检测框NMS阈值
        # 图像预处理参数（针对COCO优化）
        min_size=800,  # 最小输入尺寸
        max_size=1333  # 最大输入尺寸
    ).to(device)

    model.eval()
    print("模型加载完成，进入评估模式")

    # 获取内置转换器
    transform = model.transform

    proposals_dict = {}

    # 获取所有图像文件（train和val）
    train_image_files = [f for f in os.listdir(train_image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    val_image_files = [f for f in os.listdir(val_image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    # 合并所有图像文件路径
    all_image_files = []
    for img_file in train_image_files:
        all_image_files.append((os.path.join(train_image_dir, img_file), 'train2014', img_file))
    for img_file in val_image_files:
        all_image_files.append((os.path.join(val_image_dir, img_file), 'val2014', img_file))


    print(f"总共找到 {len(all_image_files)} 张图像")
    print(f"训练集图像: {len(train_image_files)}")
    print(f"验证集图像: {len(val_image_files)}")

    # 添加可视化标志
    visualize_done = False
    processed_count = 0

    for img_idx, (img_path, dataset_split, img_file) in enumerate(
            tqdm(all_image_files, desc="生成RPN建议框")):
        image_id = f"{dataset_split}_{os.path.splitext(img_file)[0]}"

        try:
            # 读取原始图像并记录尺寸
            orig_image = Image.open(img_path).convert('RGB')
            orig_size = orig_image.size  # (width, height)

            # 使用内置转换器预处理
            img_tensor = F.to_tensor(orig_image).to(device)
            images_transformed, _ = transform([img_tensor])

            # 获取预处理后的图像尺寸信息
            resized_size = images_transformed.image_sizes[0]  # (height, width)

            # 提取特征并生成提案
            with torch.no_grad():
                features = model.backbone(images_transformed.tensors)
                proposals, _ = model.rpn(images_transformed, features)

            # 获取当前图像的提案（已排序和过滤）
            img_proposals = proposals[0].cpu().numpy()

            # 转换坐标回原始尺寸
            scale_x = orig_size[0] / resized_size[1]  # 原始宽 / 缩放后宽
            scale_y = orig_size[1] / resized_size[0]  # 原始高 / 缩放后高

            # 应用缩放因子转换坐标
            img_proposals[:, [0, 2]] *= scale_x
            img_proposals[:, [1, 3]] *= scale_y

            # 确保坐标在图像范围内
            img_proposals = img_proposals.clip(0, [orig_size[0], orig_size[1],
                                                   orig_size[0], orig_size[1]])

            proposals_dict[image_id] = img_proposals.tolist()
            processed_count += 1

            # 每处理100张图像清理一次GPU内存
            if processed_count % 100 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 可视化第一张图片
            if img_idx == 0 and not visualize_done:
                print("\n[可视化] 正在显示第一张图片的建议框...")
                print(f"图像: {img_file}")
                print(f"数据集: {dataset_split}")
                print(f"原始尺寸: {orig_size[0]}x{orig_size[1]}")
                print(f"处理后尺寸: {resized_size[1]}x{resized_size[0]}")
                print(f"生成建议框数量: {len(img_proposals)}")
                print("前5个建议框坐标:")
                for i, box in enumerate(img_proposals[:5]):
                    print(f"Box {i + 1}: {box}")

                # 可视化前5个建议框
                visualize_proposals(orig_image, img_proposals, num_boxes=4,
                                    title_suffix=f"- {dataset_split} - {img_file}")
                visualize_done = True

        except Exception as e:
            print(f"处理图像 {img_path} 时出错: {str(e)}")
            proposals_dict[image_id] = []

    # 保存到文件
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(proposals_dict, f, indent=2)

    print(f"建议框已保存至: {output_file}")
    print(f"成功处理 {processed_count}/{len(all_image_files)} 张图像")
    print(f"训练集图像: {len(train_image_files)}")
    print(f"验证集图像: {len(val_image_files)}")


def generate_coco_rpn_proposals_batch_v2(train_image_dir, val_image_dir, output_file, num_proposals=100, batch_size=4,
                                         visualize_num=2):
    """
    批量处理版本，提高处理速度（适用于大量图像）
    将train2014和val2014都作为训练数据集

    参数:
        train_image_dir: COCO训练集图像目录
        val_image_dir: COCO验证集图像目录
        output_file: 输出JSON文件路径
        num_proposals: 每张图像生成的建议框数量
        batch_size: 批处理大小
        visualize_num: 要可视化的图像数量
    """
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    print("加载Faster R-CNN ResNet-50 FPN v2模型（批量处理模式）...")

    model = fasterrcnn_resnet50_fpn_v2(
        pretrained=True,
        rpn_pre_nms_top_n_test=2000,
        rpn_post_nms_top_n_test=num_proposals,
        rpn_score_thresh=0.02,
        rpn_nms_thresh=0.7,
        box_score_thresh=0.02,
        box_nms_thresh=0.6,
        min_size=800,
        max_size=1333
    ).to(device)
    model.eval()

    transform = model.transform
    proposals_dict = {}

    # 获取所有图像文件（train和val）
    train_image_files = [f for f in os.listdir(train_image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    val_image_files = [f for f in os.listdir(val_image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    # 合并所有图像文件路径
    all_image_files = []
    for img_file in train_image_files:
        all_image_files.append((os.path.join(train_image_dir, img_file), 'train2014', img_file))
    for img_file in val_image_files:
        all_image_files.append((os.path.join(val_image_dir, img_file), 'val2014', img_file))

    # ========== 在这里插入随机打乱 ==========
    import random
    random.shuffle(all_image_files)  # 打乱顺序，每次运行顺序不同

    # ========== 新增：将目标图片移至最前 ==========
    # target_filename = "COCO_train2014_000000080486.jpg"
    # target_item = None
    # for i, (path, split, fname) in enumerate(all_image_files):
    #     if fname == target_filename:
    #         target_item = all_image_files.pop(i)
    #         break
    # if target_item is not None:
    #     all_image_files.insert(0, target_item)
    #     # all_image_files.append(target_item)
    #     print(f"已将目标图片 {target_filename} 移至最前")
    # else:
    #     print(f"警告：未找到 {target_filename}，可能无法可视化")
    #
    # print("移动后前5个文件:", [fname for _, _, fname in all_image_files[:5]])
    # ============================================
    # 后续循环时，第一批次的第一张就是目标图片

    print(f"总共找到 {len(all_image_files)} 张图像")
    print(f"训练集图像: {len(train_image_files)}")
    print(f"验证集图像: {len(val_image_files)}")
    print(f"使用批量大小: {batch_size}")

    # 可视化计数器
    visualized_count = 0

    # 批量处理图像
    for batch_idx, i in enumerate(tqdm(range(0, len(all_image_files), batch_size), desc="批量处理")):
        batch_items = all_image_files[i:i + batch_size]
        batch_images = []
        batch_ids = []
        batch_info = []  # 存储图像信息用于可视化

        # 加载批次图像
        for img_path, dataset_split, img_file in batch_items:
            try:
                orig_image = Image.open(img_path).convert('RGB')
                batch_images.append(orig_image)
                image_id = f"{dataset_split}_{os.path.splitext(img_file)[0]}"
                batch_ids.append(image_id)
                batch_info.append({
                    'orig_image': orig_image,
                    'dataset_split': dataset_split,
                    'img_file': img_file
                })
            except Exception as e:
                print(f"加载图像 {img_file} 失败: {e}")
                continue

        if not batch_images:
            continue

        try:
            # 批量预处理
            batch_tensors = [F.to_tensor(img).to(device) for img in batch_images]
            images_transformed, _ = transform(batch_tensors)

            # 批量生成提案
            with torch.no_grad():
                features = model.backbone(images_transformed.tensors)
                batch_proposals, _ = model.rpn(images_transformed, features)

            # 处理每个图像的提案
            for j, (info, image_id) in enumerate(zip(batch_info, batch_ids)):
                if j >= len(batch_proposals):
                    continue

                orig_image = info['orig_image']
                orig_size = orig_image.size
                resized_size = images_transformed.image_sizes[j]

                img_proposals = batch_proposals[j].cpu().numpy()

                # 坐标转换
                scale_x = orig_size[0] / resized_size[1]
                scale_y = orig_size[1] / resized_size[0]

                img_proposals[:, [0, 2]] *= scale_x
                img_proposals[:, [1, 3]] *= scale_y

                img_proposals = img_proposals.clip(0, [orig_size[0], orig_size[1],
                                                       orig_size[0], orig_size[1]])

                proposals_dict[image_id] = img_proposals.tolist()

                # 可视化处理
                if visualized_count < visualize_num and batch_idx == 0:  # 只在第一批次可视化
                    print(f"\n[批量处理可视化] 图像 {info['img_file']}:")
                    print(f"数据集: {info['dataset_split']}")
                    print(f"原始尺寸: {orig_size[0]}x{orig_size[1]}")
                    print(f"处理后尺寸: {resized_size[1]}x{resized_size[0]}")
                    print(f"生成建议框数量: {len(img_proposals)}")
                    print("前5个建议框坐标:")
                    for k, box in enumerate(img_proposals[:5]):
                        print(f"Box {k + 1}: {box}")

                    # 可视化
                    save_name = f"rpn_4boxes_{dataset_split}_{img_file}"
                    visualize_proposals(orig_image, img_proposals, num_boxes=3,
                                        title_suffix=f"- {info['dataset_split']} - {info['img_file']} (Batch)",
                                        save_path=save_name)
                    visualized_count += 1

        except Exception as e:
            print(f"处理批次 {batch_idx} 时出错: {e}")
            # 为失败的批次添加空结果
            for image_id in batch_ids:
                if image_id not in proposals_dict:
                    proposals_dict[image_id] = []

        # 清理内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 保存结果
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(proposals_dict, f, indent=2)

    print(f"建议框已保存至: {output_file}")
    print(f"成功处理 {len(proposals_dict)}/{len(all_image_files)} 张图像")
    print(f"训练集图像: {len(train_image_files)}")
    print(f"验证集图像: {len(val_image_files)}")
    print(f"可视化了 {visualized_count} 张图像")


if __name__ == "__main__":
    # COCO数据集路径
    train_image_dir = '/root/autodl-tmp/WCA/flickr30k/mscoco/train2014'
    val_image_dir = '/root/autodl-tmp/WCA/flickr30k/mscoco/val2014'
    output_file = '/root/autodl-tmp/WCA/flickr30k/mscoco_rpn_res50_nouse_fpn_v2_proposals_complete.json'

    # 选择处理模式
    use_batch_processing = True  # 设为False使用逐张处理

    if use_batch_processing:
        # 批量处理模式（更快，但需要更多GPU内存）
        generate_coco_rpn_proposals_batch_v2(
            train_image_dir=train_image_dir,
            val_image_dir=val_image_dir,
            output_file=output_file,
            num_proposals=100,
            batch_size=16,  # 根据GPU内存调整
            visualize_num=1  # 可视化前2张图像
        )
    else:
        # 逐张处理模式（更稳定，内存需求低）
        generate_coco_rpn_proposals_v2(
            train_image_dir=train_image_dir,
            val_image_dir=val_image_dir,
            output_file=output_file,
            num_proposals=100
        )
