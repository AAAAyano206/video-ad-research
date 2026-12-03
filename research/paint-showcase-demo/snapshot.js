window.DEMO_SNAPSHOT = {
  "receipts": {
    "wheel": {
      "原母版 SHA-256": "8998bea8e1ef2fe29d63e5e7456c92a03e83f2d85520350dd56591026b980d7e",
      "实际成片 SHA-256": "241c6d9e6fdc31377d12279bf160dad2b1721366d0de2e7aa8e8396988f9654b",
      "轮面目标引导 SHA-256": "ad7f03be7a894694c260e899f4ea868eb3baaabe255b9a126d91936e5ef0eed8",
      "ModelArts 原 H3 VAE 作业": {
        "encodes": {
          "original": {
            "工位": 2,
            "秒": 7.035
          },
          "wheels": {
            "工位": 4,
            "秒": 7.036
          }
        },
        "decodes": {
          "original": {
            "工位": 2,
            "秒": 11.029
          },
          "wheels-isolated": {
            "工位": 2,
            "秒": 11.027
          },
          "wheels-latent-only": {
            "工位": 4,
            "秒": 8.037
          }
        }
      },
      "隔离权重": {
        "位置": "post_quant_conv",
        "秩": 3,
        "留出误差": [
          0.011495852995805503,
          0.01129948050259769
        ]
      },
      "Hypit 实际构建": [
        {
          "作业": "bld_20261202T233501532Z_A70164ABC9",
          "秒": 3.427,
          "本地操作数": 3
        },
        {
          "作业": "bld_20261202T233553656Z_1C672B4422",
          "秒": 3.859,
          "本地操作数": 3
        }
      ],
      "本次新增文生视频调用数": 0,
      "最终八项检查通过": true
    },
    "paint": {
      "原母版 SHA-256": "8998bea8e1ef2fe29d63e5e7456c92a03e83f2d85520350dd56591026b980d7e",
      "实际成片数量": 100,
      "主技术验收通过数": 100,
      "更严格颜色压测通过数": 75,
      "Hypit 本地操作数": 303,
      "本次新增文生视频调用数": 0,
      "同一光色的代表样片 SHA-256": {
        "variant-007": "ade61b6da9a59349bbee02c76878a68135552ba317df771a60007669197c8e32",
        "variant-017": "8936c029a65d5c43b05011a487856eae5392d5281a5ab9ca33e91f87b589c1ce",
        "variant-027": "e905bb61e1d3d1e5de1388461e366da5ec41b19793da07842f48cbaf70e8a64e",
        "variant-037": "606d104997249dcfc7a77457ce065155233976dd9b6f28982d34e1d2c7b0f5aa",
        "variant-047": "fd88487d80859073ab1ce7d69de1aeb65d215ff4c08839ef0785b56c17f56d2a",
        "variant-057": "4749c038f445d2794e95e30605b8635291b8d07837858f55789d02c8d287cf08",
        "variant-067": "f17034264c9263848ae5e658b3b3f153ea35a315ff05b84581be12429a74d99a",
        "variant-077": "be41f2f0f7a80bfa0a7b1fbfc765fd1ca9589b4e97b9af0d74d7ffa770f4b103",
        "variant-087": "52ae13abcc1d3876cc751b980564a5b66c19965f63b123154f9386e152745eb9",
        "variant-097": "06361f2b6ff66dab52a565ade09e0430e4d8d1e91203acbaa99df4236ed37770"
      }
    }
  },
  "paints": [
    {
      "id": "variant-007",
      "file": "paint-variant-007.mp4",
      "poster": "paint-variant-007.jpg",
      "title": "宝石红"
    },
    {
      "id": "variant-017",
      "file": "paint-variant-017.mp4",
      "poster": "paint-variant-017.jpg",
      "title": "钴蓝"
    },
    {
      "id": "variant-027",
      "file": "paint-variant-027.mp4",
      "poster": "paint-variant-027.jpg",
      "title": "翡翠绿"
    },
    {
      "id": "variant-037",
      "file": "paint-variant-037.mp4",
      "poster": "paint-variant-037.jpg",
      "title": "砂岩铜"
    },
    {
      "id": "variant-047",
      "file": "paint-variant-047.mp4",
      "poster": "paint-variant-047.jpg",
      "title": "李子紫"
    },
    {
      "id": "variant-057",
      "file": "paint-variant-057.mp4",
      "poster": "paint-variant-057.jpg",
      "title": "石墨灰"
    },
    {
      "id": "variant-067",
      "file": "paint-variant-067.mp4",
      "poster": "paint-variant-067.jpg",
      "title": "珍珠白"
    },
    {
      "id": "variant-077",
      "file": "paint-variant-077.mp4",
      "poster": "paint-variant-077.jpg",
      "title": "海松青"
    },
    {
      "id": "variant-087",
      "file": "paint-variant-087.mp4",
      "poster": "paint-variant-087.jpg",
      "title": "熔岩橙"
    },
    {
      "id": "variant-097",
      "file": "paint-variant-097.mp4",
      "poster": "paint-variant-097.jpg",
      "title": "烟粉"
    }
  ],
  "reference": {
    "files": {
      "source": "h3-example-master.png",
      "reference": "h3-example-reference.png"
    },
    "elapsed": 19.45
  }
};
