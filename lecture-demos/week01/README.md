# Week 1 · Data collection

Open [API Explorer](https://huggingface.co/spaces/Nipun/api-testing), select **List Items**, then click **Send**. In DevTools, use **Network → Fetch/XHR** to inspect the JSON response. [Watch the lecture demo](https://youtu.be/W76ktQa7BB8?t=3415).

Use the same Space from a terminal or a notebook. The base URL for HTTP clients is `https://nipun-api-testing.hf.space`. No key or local server is required.

```sh
curl -sS https://nipun-api-testing.hf.space/items | jq '.items[].name'
curl -sS 'https://nipun-api-testing.hf.space/greet?name=Alice'
```

Try the [curl examples](curl_demos.sh), the Python scripts in this folder or the [API reference](https://nipun-api-testing.hf.space/docs). The class shares this Space. Use dummy values and disposable test files. The list of items can change.

For the scraping exercise, open the [movie library](https://nipunbatra.github.io/stt-ai-teaching/html/sample-movie-website.html) and explore its markup in the [DOM Tree Viewer](https://nipunbatra.github.io/dom-tree-viewer/). The separate OMDb movie lookup exercise requires your own OMDb key.
