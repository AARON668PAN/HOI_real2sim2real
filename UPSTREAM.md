# 上游出处

这个仓库是 hard fork：`holosoma/` 和 `hoifhli_release/` 的源码已经直接提交在这里，
不再通过 clone + patch 获取。改动和上游代码混在一起，不做区分——这是有意的，
维护两套"谁的代码"的账本比它带来的好处更贵。

分叉自：

| 目录 | 上游 | 分叉时的 commit | 许可证 |
| --- | --- | --- | --- |
| `holosoma/` | https://github.com/amazon-far/holosoma | `5b61d5768bc8e44710e2983db6263e174193981c` | Apache 2.0（见 `holosoma/LICENSE`） |
| `hoifhli_release/` | https://github.com/zhenkirito123/hoifhli_release | `2f16006d249acff0e79ec3429a993c086ccc54d4` | **无许可证文件** |

## 两条约束

**hoifhli_release 没有 LICENSE**，默认即 All Rights Reserved。所以这个仓库
**必须保持 private**。要公开或给外部之前，得把 `hoifhli_release/` 拆回 clone + patch 的形式。

**holosoma 是 Apache 2.0**，允许再分发与修改，条件是保留 `holosoma/LICENSE` 和版权声明。
本仓库对其中若干文件做了修改，主要在
`src/holosoma_retargeting/holosoma_retargeting/{src,config_types,examples}/`。

## 想知道我们到底改了什么

hard fork 之后仓库里不再留 diff。要比对就临时 clone 一份上游：

```bash
git clone https://github.com/amazon-far/holosoma /tmp/holosoma-upstream
git -C /tmp/holosoma-upstream checkout 5b61d5768bc8e44710e2983db6263e174193981c
diff -ru /tmp/holosoma-upstream/src holosoma/src | less
```
