import dotenv from 'dotenv'
import { OpenAIEmbeddings } from '@langchain/openai'
import { MilvusClient, MetricType } from '@zilliz/milvus2-sdk-node'
import path from 'path'
import { get } from 'http'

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

    console.log('Deleting diary entry...')
    const deleteId = 'diary_006'

    const result = await client.delete({
      collection_name: COLLECTION_NAME,
      filter: `id == "${deleteId}"`
    })

    console.log(`✓ Deleted ${result.delete_cnt} record(s)`);
    console.log(`  ID: ${deleteId}\n`);

  } catch (err) {
    console.log(err)
  }
}

await main(query)