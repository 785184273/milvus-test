import dotenv from 'dotenv'
import { OpenAIEmbeddings } from '@langchain/openai'
import { MilvusClient, DataType, MetricType, IndexType } from '@zilliz/milvus2-sdk-node'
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

// 获取向量
const getEmbedding = async (text) => {
  return await embedding.embedQuery(text)
}

const client = new MilvusClient({
  address: 'localhost:19530'
})

const main = async () => {
  try {
    console.log('Connection to Milvus...')
    await client.connectPromise
    console.log('✓ Connected\n')

    console.log('Updating diary entry...')
    const insertData = [
      {
        id: 'diary_006',
        content: '今天是2026-04-20很开心！！！，本来今天项目是要发版的，但是可能测试和老板没对齐发版日期，测试说23号发版，但是老板一直以为是今天，下班了才知道今天没发，于是我们很早的就下班回家了，有很多时间可以自己学习，开心！！！',
        date: '2026-04-20',
        mood: 'very happy',
        tags: ['工作', '发版', '准点下班']
      }
    ]

    const data = await Promise.all(insertData.map(async item => {
      return {
        ...item,
        vector: await getEmbedding(item.content)
      }
    }))

    const result = await client.upsert({
      collection_name: COLLECTION_NAME,
      data
    })

    console.log(result)

  } catch (err) {
    console.log('err: ', err)
  }
}

main()

