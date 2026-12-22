# Security

## Supported versions

Fixes go into the latest release only.

## Reporting a vulnerability

Please do not open a public issue. Report it privately through GitHub: on the
repository's **Security** tab, choose **Report a vulnerability**. The aim is to reply
within a week and to credit you in the release notes if you would like that.

Nanse has no dependencies and reads files that may come from anyone: GGUF files, a
model's config.json and its safetensors index. The most likely issues are a crafted file
that makes it crash with an error other than its own, hang, or take far more memory or
time than the file's size calls for. A prediction or a size that is wrong for a
well-formed file is a bug worth reporting too.
