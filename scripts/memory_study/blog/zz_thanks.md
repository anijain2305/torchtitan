# Thank you

This post is the result of many people teaching me the right way to approach a
problem like this one. A big thank you to:

- **[Shuhua Yu](https://x.com/shuhuayu_)**, for the [scaling study of Kimi K3 on 512
  GB200s](https://shuhuayu.github.io/studies/kimi-k3.html) that came before
  this one. Shuhua also did the hard job of actually running the pretraining
  on 512 GPUs at many different context lengths, and fought through many
  subtle issues that this roofline silently benefits from. Those runs also
  exposed flaws in this roofline model. Great thanks to him!
- **[Tianyu Liu](https://x.com/__tianyu)**, for spending three hours with me on the post and finding big
  holes in both my understanding and the post.
- **[Sanket Purandare](https://x.com/sanketpurandare)**, for motivating the TorchTitan team to focus on
  rooflines, and for valuable input that made the post more comprehensive.
- **Natalia Gimelshein**, for sharing the practical advice that is common
  knowledge in distributed training, which my first drafts had completely
  missed.
- **[Edward Yang](https://x.com/ezyang)**, for the DeepSeek-V3 roofline post that inspired this one, and
  for valuable input and fixes.
- **Chien-Chin Huang**, for using this study to model the open-weight Muse
  Spark model, and for finding the opportunities for remat and offload that
  were missing from the recipe.
- **The entire [TorchTitan team](https://x.com/pytorch_titan)**, for listening to me ramble for an hour and a
  half, and for the invaluable input that improved this post.
