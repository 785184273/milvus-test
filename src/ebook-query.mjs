import dotenv from 'dotenv'
import { MilvusClient, MetricType } from '@zilliz/milvus2-sdk-node'
import { OpenAIEmbeddings } from '@langchain/openai'
import path from 'path'

const __dirname = import.meta.dirname

dotenv.config({
  path: path.resolve(__dirname, '../.env')
})

const client = new MilvusClient({
  address: 'localhost:19530'
})

const dimensions = 1024

// 集合名称
const COLLECTION_NAME = 'ebook_collection'

const embeddings = new OpenAIEmbeddings({
  apiKey: process.env.OPEN_AI_API_KEY,
  model: process.env.OPEN_AI_EMBEDDING_MODEL,
  configuration: {
    baseURL: process.env.OPEN_AI_BASE_URL
  },
  dimensions
})

/** 获取向量 */
const getVector = async (text) => {
  return await embeddings.embedQuery(text)
}

const main = async (query) => {
  try {
    const queryVector = await getVector(query)
    
    console.log('链接数据库')
    client.connectPromise;
    console.log('数据库链接成功')

    console.log('加载集合')
    // 加载
    client.loadCollection({
      collection_name: COLLECTION_NAME
    })
    console.log('集合加载成功')

    // 开始查询
    const result = await client.search({
      collection_name: COLLECTION_NAME,
      data: queryVector,
      limit: 3,
      metric_type: MetricType.COSINE,
      output_fields: [
        'id', 'content', 'chapter_num'
      ]
    })

    result.results.forEach((item, index) => {
      const { id, content, chapter_num} = item;
      console.log(`chapter: 第${chapter_num}章节`)
      console.log('content: ', content + '\n')
    })

  } catch (err) {
    console.error(err)
  }

}
main('鸠摩智会哪些武功？')
