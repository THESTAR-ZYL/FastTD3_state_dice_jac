"""
神经元休眠统计工具

完全按照ReDo论文的实现逻辑：
- Hook注册在Linear/Conv2d层上，而不是ReLU层
- 在hook中显式调用F.relu来获取激活值
- 使用torch.inference_mode()装饰器
- normalized_score = score / (score.mean() + 1e-9)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional
from collections import defaultdict


class DormantNeuronTracker:
    """
    跟踪和统计神经网络中的休眠神经元
    
    使用相对激活分数来定义休眠神经元：
    s_i^ℓ = E[|h_i^ℓ(x)|] / (1/H^ℓ * Σ_k E[|h_k^ℓ(x)|])
    
    其中 s_i^ℓ ≤ τ 的神经元被认为是休眠的
    """
    
    def __init__(
        self,
        tau: float = 0.1,
        max_recent_passes: int = 1,
    ):
        """
        初始化休眠神经元跟踪器
        
        完全对齐ReDo代码：基于最近的forward pass计算统计
        
        Args:
            tau: 休眠阈值，神经元的相对分数 ≤ tau 时被认为是休眠的
            max_recent_passes: 最大保留的forward pass数量（默认1，完全对齐ReDo的单次计算）
        """
        self.tau = tau
        self.max_recent_passes = max_recent_passes
        
        # 存储每个层的激活值（用于即时计算，类似ReDo）
        # key: layer_name, value: list of activations from recent forward passes
        # 注意：为了完全对齐ReDo，我们存储最近的激活值而不是累积和
        self.recent_activations: Dict[str, List[torch.Tensor]] = {}
        # 存储hook句柄
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []
        
    def register_model(self, model: nn.Module, name: str, verbose: bool = True):
        """
        为模型注册激活跟踪
        
        按照ReDo代码的逻辑：hook注册在Linear/Conv2d层上，而不是ReLU层
        
        Args:
            model: 要跟踪的神经网络模型
            name: 模型的名称（如 'actor' 或 'critic'）
            verbose: 是否打印注册的层信息
        """
        # 为所有Linear和Conv2d层注册hook（按照ReDo的实现）
        layers_found = []
        for layer_name, layer in model.named_modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                full_name = f"{name}.{layer_name}"
                layers_found.append(full_name)
                
                # 初始化激活值列表（用于即时计算）
                if full_name not in self.recent_activations:
                    self.recent_activations[full_name] = []
                
                # 注册forward hook（注册在Linear/Conv2d层上）
                hook = layer.register_forward_hook(
                    self._create_activation_hook(full_name)
                )
                self.hooks.append(hook)
        
        if verbose:
            print(f"\n[休眠神经元跟踪器] 为模型 '{name}' 注册了 {len(layers_found)} 个层:")
            for layer_name in layers_found:
                print(f"  - {layer_name}")
            print()
    
    def _create_activation_hook(self, layer_name: str):
        """
        创建激活hook函数
        
        完全按照ReDo代码的逻辑：
        - 使用torch.inference_mode()装饰器
        - 在hook中显式调用F.relu来获取激活值
        - ReLU has to be called explicitly here because the hook is attached to the conv/linear layer
        
        Args:
            layer_name: 层的完整名称
        """
        @torch.inference_mode()
        def hook_fn(module: nn.Linear | nn.Conv2d, input: tuple[torch.Tensor], output: torch.Tensor) -> None:
            """
            Get the activations of a layer with relu nonlinearity.
            ReLU has to be called explicitly here because the hook is attached to the conv/linear layer.
            
            完全按照ReDo代码的实现：存储激活值而不是累积
            """
            # 显式调用ReLU（按照ReDo代码）
            activation = F.relu(output)  # shape: [batch_size, num_neurons, ...]
            
            # 存储激活值（按照ReDo的方式，存储完整的activation tensor）
            # 注意：ReDo代码中activations[name] = F.relu(output)，直接存储
            self.recent_activations[layer_name].append(activation.detach().clone())
            
            # 限制存储数量（只保留最近的N次forward pass，完全对齐ReDo）
            if len(self.recent_activations[layer_name]) > self.max_recent_passes:
                self.recent_activations[layer_name].pop(0)  # 移除最旧的
        
        return hook_fn
    
    def _remove_hooks(self):
        """移除所有注册的hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
    
    @torch.inference_mode()
    def get_dormant_statistics(self) -> Dict[str, Dict]:
        """
        获取休眠神经元统计信息
        
        完全按照ReDo代码的实现逻辑：
        - 基于最近的激活值计算（类似ReDo的run_redo函数）
        - normalized_score = score / (score.mean() + 1e-9)
        - Divide by activation mean to make the threshold independent of the layer size
        - 如果 normalized_score <= tau，则该神经元是休眠的
        - Last activation are the q-values/outputs, which are never reset (按照ReDo代码)
        
        Returns:
            包含每个网络整体休眠神经元统计信息的字典，key为网络名称（如'actor', 'critic_q1', 'critic_q2'）
        """
        # 按模型分组，每个模型排除最后一层（按照ReDo代码："Last activation are the q-values, which are never reset"）
        layers_by_model = {}
        for layer_name, activations_list in self.recent_activations.items():
            if len(activations_list) == 0:
                continue
            # 提取模型名称（第一个点之前的部分）
            model_name = layer_name.split('.', 1)[0]
            if model_name not in layers_by_model:
                layers_by_model[model_name] = []
            layers_by_model[model_name].append((layer_name, activations_list))
        
        # 按网络统计整体休眠比例
        network_stats = {}
        
        for model_name, layers in layers_by_model.items():
            # 处理每个模型，排除每个模型的最后一层
            layers_to_process = []
            if len(layers) > 1:
                layers_to_process.extend(layers[:-1])  # 排除每个模型的最后一层
            else:
                layers_to_process.extend(layers)  # 如果只有一个层，保留它
            
            # 统计该网络所有层的总神经元数和休眠神经元数
            total_neurons = 0
            total_dormant = 0
            
            for layer_name, activations_list in layers_to_process:
                if len(activations_list) == 0:
                    continue
                
                # 合并所有激活值（完全按照ReDo代码的逻辑）
                # ReDo代码：直接使用activations[name]，我们这里合并所有最近的激活值
                activation = torch.cat(activations_list, dim=0)  # shape: [total_batch_size, num_neurons, ...]
                
                # 计算绝对激活值的均值（完全按照ReDo代码）
                # Taking the mean here conforms to the expectation under D in the main paper's formula
                if activation.ndim == 4:
                    # Conv2d layer: mean over (batch, height, width)
                    score = activation.abs().mean(dim=(0, 2, 3))  # shape: [out_channels]
                else:
                    # Linear layer: mean over batch dimension
                    score = activation.abs().mean(dim=0)  # shape: [out_features]
                
                # 计算normalized_score：score / (score.mean() + 1e-9)
                # Divide by activation mean to make the threshold independent of the layer size
                # see https://github.com/google/dopamine/blob/ce36aab6528b26a699f5f1cefd330fdaf23a5d72/dopamine/labs/redo/weight_recyclers.py#L314
                normalized_score = score / (score.mean() + 1e-9)
                
                # 创建mask（完全按照ReDo代码）
                layer_mask = torch.zeros_like(normalized_score, dtype=torch.bool)
                if self.tau > 0.0:
                    layer_mask[normalized_score <= self.tau] = True
                else:
                    # tau=0时，只标记完全为0的神经元
                    layer_mask[torch.isclose(normalized_score, torch.zeros_like(normalized_score))] = True
                
                num_neurons = score.numel()
                num_dormant = layer_mask.sum().item()
                
                # 累加到网络总数
                total_neurons += num_neurons
                total_dormant += num_dormant
            
            # 计算网络的整体休眠比例
            dormant_fraction = (total_dormant / total_neurons * 100.0) if total_neurons > 0 else 0.0
            
            network_stats[model_name] = {
                'total_neurons': total_neurons,
                'dormant_count': total_dormant,
                'dormant_fraction': dormant_fraction,  # 百分比形式
            }
        
        return network_stats
    
    def reset_statistics(self):
        """
        重置所有统计信息（清空最近的激活值）
        完全对齐ReDo：每次计算后可以清空，基于新的forward pass计算
        """
        for layer_name in self.recent_activations.keys():
            self.recent_activations[layer_name].clear()
    
    def print_statistics(self, step: int = None):
        """
        打印休眠神经元统计信息
        
        按网络统计整体休眠比例（q1网络、q2网络、actor网络）
        
        Args:
            step: 当前训练步数（可选）
        """
        stats = self.get_dormant_statistics()
        
        if not stats:
            print("暂无激活统计数据")
            return
        
        print("\n" + "=" * 80)
        if step is not None:
            print(f"休眠神经元统计 (Step: {step}, τ={self.tau})")
        else:
            print(f"休眠神经元统计 (τ={self.tau})")
        print("=" * 80)
        
        # 按网络名称排序打印，确保顺序一致
        network_names = sorted(stats.keys())
        
        for network_name in network_names:
            network_stats = stats[network_name]
            print(f"\n网络: {network_name}")
            print(f"  总神经元数: {network_stats['total_neurons']}")
            print(f"  休眠神经元数: {network_stats['dormant_count']}")
            print(f"  休眠比例: {network_stats['dormant_fraction']:.2f}%")
        
        print("=" * 80 + "\n")
    
    def get_wandb_logs(self) -> Dict[str, float]:
        """
        获取用于wandb记录的日志字典
        
        按网络记录整体休眠比例（q1网络、q2网络、actor网络）
        
        Returns:
            包含每个网络整体休眠统计信息的字典
        """
        stats = self.get_dormant_statistics()
        logs = {}
        
        for network_name, network_stats in stats.items():
            # 使用网络名称作为key
            safe_name = network_name.replace('.', '_')
            logs[f'dormant/{safe_name}_fraction'] = network_stats['dormant_fraction']
            logs[f'dormant/{safe_name}_count'] = float(network_stats['dormant_count'])
        
        return logs
    
    def __del__(self):
        """析构函数，确保清理hooks"""
        self._remove_hooks()

