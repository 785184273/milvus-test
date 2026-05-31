import dotenv from 'dotenv'
import { OpenAIEmbeddings } from '@langchain/openai'
import { MilvusClient, MetricType } from '@zilliz/milvus2-sdk-node'
import path from 'path'

const envPath = path.resolve(import.meta.dirname, '../.env')

dotenv.config({
  path: envPath
})

const COLLECTION_NAME = 'ai_diary'
const VECTOR_DIM = 1024

const embedding = new OpenAIEmbeddings({
  apiKey: process.env.OPEN_AI_API_KEY,
  model: process.env.OPEN_AI_EMBEDDING_MODEL,
  configuration: {
    baseURL: process.env.OPEN_AI_BASE_URL
  },
  dimensions: VECTOR_DIM
})

const client = new MilvusClient({
  address: 'localhost:19530'
})

const query = '关于项目发版的日记'

const getVector = async (text) => {
  return await embedding.embedQuery(text)
}

const main = async (query) => {
  try {
    console.log('Connection to Milvus...')
    await client.connectPromise
    console.log('✓ Connected\n')

    const queryVector = await getVector(query)

    /**
     * 开始执行搜索
     */
    console.log(`Query: "${query}"\n`);
    const searchResult = await client.search({
      collection_name: COLLECTION_NAME,
      data: queryVector,
      limit: 1,
      metric_type: MetricType.COSINE
    })
    console.log(`Found ${searchResult.results.length} results:\n`);

    searchResult.results.forEach((item, index) => {
      console.log(`${index + 1}. [Score: ${item.score.toFixed(4)}]`);
      console.log(`  ID: ${item.id}`);
      console.log(`  Date: ${item.date}`);
      console.log(`  Mood: ${item.mood}`);
      console.log(`  Tags: ${item.tags?.join(', ')}`);
      console.log(`  Content: ${item.content}\n`);
    })

  } catch (err) {
    console.log(err)
  }
}

await main(query)