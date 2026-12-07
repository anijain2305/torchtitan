# Closing Thoughts

If you have reached this section, I hope this was helpful. I learnt a lot by
working from first principles. The TorchTitan team is now planning to formalize
this playbook in the repo, so that we can run this kind of study for every new
model and give reasonable parallelism configs early.

The goals of this post are mixed: personal learning (those nuggets), and a
playbook that uses a performance model to find fast parallelism configs. But I
think the main takeaway is simple: build a performance model like this yourself, once. The
playbook carries over, but the model you have to build for your own setup. If I
convince one of you to do that, I will call this post a success.

This is also my first attempt at building such a performance model, so I am
sure
a seasoned infra engineer can point out mistakes or overlooked details that
would make it more precise. I would be happy to chat and improve it, so please
[let me know](https://github.com/anijain2305/anijain2305.github.io/issues).

Finally, you can read this post as one long advertisement for the
[fake PG](https://github.com/pytorch/torchtitan/blob/main/docs/debugging.md#fake-backend-debugging).
It is the central piece of this playbook, and it lets you do a lot on a single
GPU instead of waiting for a cluster.

## Notes
